"""Mô phỏng Federated Learning tuần tự (I1).

Vì sao không dùng Flower như kế hoạch ban đầu: embedding đã tính sẵn nên mỗi round chỉ mất vài giây;
một simulator tuần tự viết tay nhanh hơn nhiều, không cần Ray, và dễ kiểm chứng (tests/test_simulator.py
kiểm tra FedAvg đúng là trung bình có trọng số, client không thấy dữ liệu của nhau, lịch modality đúng).

Một lần chạy = (kịch bản, phương pháp, seed). Kết quả trả về là một dict, ghi thành một dòng JSONL.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from mmfl.data.splits import client_modalities
from mmfl.eval.metrics import SCENARIOS, classification_scores
from mmfl.methods.registry import MethodSpec, get_method
from mmfl.models.reference import AdapterFusion, PrototypeCompletion, count_params, modality_dropout

BYTES = 4  # float32


# ---------------------------------------------------------------- model

def build_model(spec: MethodSpec, num_classes: int, seed: int, dim: int = 512):
    torch.manual_seed(seed)
    m = AdapterFusion(num_classes, dim, use_adapters=spec.adapters, txt_near_identity=spec.txt_near_identity)
    if spec.prototypes:
        m = PrototypeCompletion(m, num_classes, dim)
    return m


def _base(model):
    return model.base if isinstance(model, PrototypeCompletion) else model


# ---------------------------------------------------------------- modalities

def effective_modalities(spec: MethodSpec, client: dict, rnd: int) -> tuple[bool, bool]:
    if spec.ignore_missing:
        has_i, has_t = True, True
    else:
        has_i, has_t = client_modalities(client, rnd)
    if spec.force_modality == "image":
        has_t = False
    elif spec.force_modality == "text":
        has_i = False
    return has_i, has_t


# ---------------------------------------------------------------- local training

def task_loss(logits, y):
    """Một nhãn: cross-entropy. Nhiều nhãn (y là ma trận 0/1, vd MM-IMDb): BCE trên từng lớp."""
    if y.dim() == 2:
        return F.binary_cross_entropy_with_logits(logits, y)
    return F.cross_entropy(logits, y)


def _prefill_prototypes(model, img, txt, y, mask):
    """Lúc train (biết nhãn): modality thiếu = prototype của lớp đúng."""
    has_i, has_t = mask[:, :1], mask[:, 1:]
    txt = has_t * txt + (1 - has_t) * has_i * model.p_txt[y]
    img = has_i * img + (1 - has_i) * has_t * model.p_img[y]
    return img, txt, torch.clamp(mask + mask.flip(1), max=1.0)


def local_train(model, data, idx, mask_row, spec: MethodSpec, cfg, gen, global_state=None):
    tr = cfg["train"]
    bs, lr, epochs = tr["batch_size"], tr["lr"], cfg["fl"]["local_epochs"]
    base = _base(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    g_params = None
    if spec.prox_mu > 0 and global_state is not None:
        g_params = {k: v.detach().clone() for k, v in global_state.items() if k in dict(model.named_parameters())}
    adapter_names = [n for n, _ in base.named_parameters() if "adapter" in n]
    inner_lr = float(cfg.get("method", {}).get("meta_inner_lr", 0.01))
    n = len(idx)
    for _ in range(epochs):
        perm = idx[torch.randperm(n, generator=gen).to(idx.device)]
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            img, txt, y, yp = data.img[b], data.txt[b], data.y[b], data.yp[b]
            mask = mask_row.expand(len(b), 2)
            if spec.meta and len(b) >= 4:
                loss = _fomaml_step(base, adapter_names, img, txt, y, mask, inner_lr, gen)  # noqa: F841
            else:
                m = modality_dropout(mask, spec.p_drop, gen)
                if spec.prototypes:
                    ii, tt, mm = _prefill_prototypes(model, img, txt, yp, m)
                    logits = base(ii, tt, mm)
                else:
                    logits = model(img * m[:, :1], txt * m[:, 1:], m)
                loss = task_loss(logits, y)
                if g_params is not None:
                    loss = loss + spec.prox_mu / 2 * sum(((p - g_params[k]) ** 2).sum()
                                                          for k, p in model.named_parameters() if k in g_params)
                opt.zero_grad()
                loss.backward()
            opt.step()


def _fomaml_step(base, adapter_names, img, txt, y, mask, inner_lr, gen):
    """Meta-Adapter (RQ7, bản rút gọn kiểu 3FM): support = nửa batch bị ẩn ngẫu nhiên 1 modality,
    query = nửa còn lại với modality thật của client. Bước trong: 1 bước SGD trên ADAPTER theo support.
    Bước ngoài (first-order): gradient của loss query tại adapter đã thích nghi đưa về adapter gốc;
    fusion/head nhận gradient của query như bình thường. Gradient được ghi vào .grad, chưa step."""
    h = len(y) // 2
    params = dict(base.named_parameters())
    sup_mask = modality_dropout(mask[:h], 1.0, gen)
    sup_logits = base(img[:h] * sup_mask[:, :1], txt[:h] * sup_mask[:, 1:], sup_mask)
    sup_loss = task_loss(sup_logits, y[:h])
    grads = torch.autograd.grad(sup_loss, [params[n] for n in adapter_names], allow_unused=True)
    adapted = {}
    for n, g in zip(adapter_names, grads):
        a = (params[n] - inner_lr * (g if g is not None else 0)).detach().requires_grad_(True)
        adapted[n] = a
    merged = {**{k: v for k, v in params.items() if k not in adapted}, **adapted}
    qm = mask[h:]
    q_logits = functional_call(base, merged, (img[h:] * qm[:, :1], txt[h:] * qm[:, 1:], qm))
    q_loss = task_loss(q_logits, y[h:])
    for p in base.parameters():
        p.grad = None
    q_loss.backward()
    for n, a in adapted.items():
        params[n].grad = a.grad.clone() if a.grad is not None else None
    return q_loss


# ---------------------------------------------------------------- aggregation

def aggregate(global_model, states, sizes, has_mods, spec: MethodSpec):
    """FedAvg có trọng số theo số mẫu. modality_aware: adapter ảnh/chữ chỉ lấy trung bình
    trên các client có modality đó trong round này (client khác không gửi phần đó)."""
    new = {}
    g = global_model.state_dict()
    for k in g:
        if not torch.is_floating_point(g[k]) or k in {"p_img", "p_txt"}:
            new[k] = g[k]
            continue
        sel = list(range(len(states)))
        if spec.modality_aware and "img_adapter" in k:
            sel = [i for i in sel if has_mods[i][0]]
        if spec.modality_aware and "txt_adapter" in k:
            sel = [i for i in sel if has_mods[i][1]]
        if not sel:
            new[k] = g[k]
            continue
        tot = float(sum(sizes[i] for i in sel))
        new[k] = sum(states[i][k] * (sizes[i] / tot) for i in sel)
    global_model.load_state_dict(new)


def upload_params(model, has_mod, spec: MethodSpec) -> int:
    n = 0
    for name, p in model.named_parameters():
        if spec.modality_aware and "img_adapter" in name and not has_mod[0]:
            continue
        if spec.modality_aware and "txt_adapter" in name and not has_mod[1]:
            continue
        n += p.numel()
    return n


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def predict(model, data, scenario, chunk=8192, force=None):
    model.eval()
    hi, ht = SCENARIOS[scenario]
    if force == "image":   # Uni-ảnh: model không bao giờ nhìn chữ
        ht = 0.0
    elif force == "text":
        hi = 0.0
    out = []
    for s in range(0, len(data), chunk):
        img, txt = data.img[s:s + chunk], data.txt[s:s + chunk]
        mask = torch.tensor([hi, ht], dtype=img.dtype, device=img.device).expand(len(img), 2)
        logits = model(img * mask[:, :1], txt * mask[:, 1:], mask)
        out.append((logits > 0).float() if data.multilabel else logits.argmax(1))
    model.train()
    return torch.cat(out)


def eval_scenarios(model, test, force=None):
    """Một nhãn: acc + macro-F1; per_class = accuracy từng lớp.
    Nhiều nhãn: khóa "acc" chứa micro-F1 (chỉ số chính của MM-IMDb), "macro_f1" = macro-F1 trên các nhãn;
    per_class = F1 trung bình từng mẫu, gom theo nhãn chính (để tính Gap theo phân phối của client)."""
    if test.multilabel:
        return _eval_multilabel(model, test, force)
    res, per_class = {}, {}
    y = test.y.cpu().numpy()
    for sc in SCENARIOS:
        p = predict(model, test, sc, force=force).cpu().numpy()
        res[sc] = classification_scores(y, p)
        correct = np.bincount(y, weights=(p == y).astype(float), minlength=test.num_classes)
        per_class[sc] = 100 * correct / np.maximum(np.bincount(y, minlength=test.num_classes), 1)
    return res, per_class


def _eval_multilabel(model, test, force=None):
    from sklearn.metrics import f1_score

    res, per_class = {}, {}
    y = test.y.cpu().numpy().astype(int)
    yp = test.yp.cpu().numpy()
    for sc in SCENARIOS:
        p = predict(model, test, sc, force=force).cpu().numpy().astype(int)
        res[sc] = {"acc": 100 * f1_score(y, p, average="micro", zero_division=0),
                   "macro_f1": 100 * f1_score(y, p, average="macro", zero_division=0)}
        tp = (p * y).sum(1)
        denom = p.sum(1) + y.sum(1)
        f1s = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 1.0)
        tot = np.bincount(yp, weights=f1s, minlength=test.num_classes)
        per_class[sc] = 100 * tot / np.maximum(np.bincount(yp, minlength=test.num_classes), 1)
    return res, per_class


def fusion_share(model) -> dict:
    """Chẩn đoán (S1): lớp fusion dồn trọng số cho chữ bao nhiêu. txt_share = ‖W_chữ‖ / (‖W_ảnh‖ + ‖W_chữ‖),
    W là các cột của lớp fusion nối với embedding ảnh / chữ. Chỉ là chỉ báo gần đúng cho 'model dựa vào chữ'."""
    base = _base(model)
    fus = getattr(base, "fusion", None)
    if fus is None:
        return {}
    w = fus[0].weight.detach()
    d = (w.shape[1] - 2) // 2
    ni, nt = w[:, :d].norm().item(), w[:, d:2 * d].norm().item()
    return {"txt_share": round(nt / max(ni + nt, 1e-12), 4)}


def update_conflict(global_state, states, mods) -> dict:
    """Chẩn đoán (S1): cosine giữa cập nhật trung bình của client CÓ chữ và client CHỈ có ảnh,
    trên các tham số dùng chung (fusion + head). Âm = hai nhóm kéo model về hai hướng ngược nhau."""
    keys = [k for k in global_state if ("fusion" in k or "head" in k) and torch.is_floating_point(global_state[k])]
    if not keys:
        return {}
    flat = lambda st: torch.cat([(st[k] - global_state[k]).flatten().float() for k in keys])  # noqa: E731
    g_t = [flat(st) for st, m in zip(states, mods) if m[0] and m[1]]
    g_i = [flat(st) for st, m in zip(states, mods) if m[0] and not m[1]]
    if not g_t or not g_i:
        return {}
    a, b = torch.stack(g_t).mean(0), torch.stack(g_i).mean(0)
    return {"upd_cos": round(F.cosine_similarity(a, b, dim=0).item(), 4)}


def scenario_of(has_mod):
    return {(True, True): "full", (True, False): "image_only", (False, True): "text_only"}.get(tuple(has_mod), "none")


# ---------------------------------------------------------------- main loop

def run(cfg: dict, split: dict, train, test, method: str, device: str = "cpu", verbose: bool = False,
        on_final=None) -> dict:
    """on_final(model): gọi một lần với model chung sau round cuối (vd để lưu trọng số); không ảnh hưởng kết quả."""
    t_start = time.time()
    spec = get_method(method, cfg)
    seed = int(split["seed"])
    R = int(cfg["fl"]["rounds"])
    C = train.num_classes
    t0 = int((cfg.get("schedule") or {}).get("text_from_round", 0) or 0)
    eval_every = int(cfg.get("eval", {}).get("every", 1))
    train, test = train.to(device), test.to(device)
    eval_on = cfg.get("eval", {}).get("on", "test")
    if eval_on == "val":  # chỉnh siêu tham số: chấm trên validation (tách từ train, client không thấy)
        vi = torch.tensor(split["val_indices"], dtype=torch.long, device=device)
        test = train.subset(vi)
    gen = torch.Generator().manual_seed(seed)

    clients = split["clients"]
    idxs = [torch.tensor(c["indices"], dtype=torch.long, device=device) for c in clients]
    if spec.aggregate == "central":
        clients = [{"id": 0, "indices": None, "missing": [], "text_from_round": 0}]
        idxs = [torch.cat(idxs)]

    model = build_model(spec, C, seed).to(device)
    P = count_params(_base(model))
    bytes_cum, one_time_bytes = 0, 0

    if spec.prototypes:  # prototype lớp của từng modality, gộp từ client có modality đó (gửi 1 lần)
        D = train.img.shape[1]
        s_img, s_txt = torch.zeros(C, D, device=device), torch.zeros(C, D, device=device)
        n_img, n_txt = torch.zeros(C, device=device), torch.zeros(C, device=device)
        for c, ix in zip(clients, idxs):
            hi, ht = effective_modalities(spec, c, R)
            y = train.yp[ix]
            if hi:
                s_img.index_add_(0, y, train.img[ix])
                n_img += torch.bincount(y, minlength=C)
                one_time_bytes += C * D * BYTES
            if ht:
                s_txt.index_add_(0, y, train.txt[ix])
                n_txt += torch.bincount(y, minlength=C)
                one_time_bytes += C * D * BYTES
        model.p_img.copy_(F.normalize(s_img / n_img.clamp(min=1)[:, None], dim=1))
        model.p_txt.copy_(F.normalize(s_txt / n_txt.clamp(min=1)[:, None], dim=1))
        bytes_cum += one_time_bytes

    local_models = [copy.deepcopy(model) for _ in clients] if spec.aggregate == "none" else None
    history = []
    for r in range(1, R + 1):
        tr0 = time.time()
        if spec.reinit_at_t0 and t0 > 0 and r == t0:
            model = build_model(spec, C, seed + 999).to(device)
        states, sizes, mods, up = [], [], [], 0
        for k, (c, ix) in enumerate(zip(clients, idxs)):
            mod = effective_modalities(spec, c, r)
            if not any(mod) or len(ix) == 0:
                continue
            mrow = torch.tensor([[float(mod[0]), float(mod[1])]], device=device)
            if spec.aggregate == "none":
                local_train(local_models[k], train, ix, mrow, spec, cfg, gen)
                continue
            if spec.aggregate == "central":   # một "client" giữ toàn bộ dữ liệu: train thẳng model chung
                local_train(model, train, ix, mrow, spec, cfg, gen)
                continue
            local = copy.deepcopy(model)
            local_train(local, train, ix, mrow, spec, cfg, gen, global_state=model.state_dict())
            states.append(local.state_dict())
            sizes.append(len(ix))
            mods.append(mod)
            up += upload_params(_base(local), mod, spec)
        diag = {}
        if spec.aggregate == "fedavg" and states:
            diag = update_conflict(model.state_dict(), states, mods)
            aggregate(model, states, sizes, mods, spec)
            diag.update(fusion_share(model))
            bytes_cum += (up + P * len(states)) * BYTES
        if spec.aggregate != "none" and (r % eval_every == 0 or r == R):
            res, _ = eval_scenarios(model, test, spec.force_modality)
            history.append({"round": r, **{sc: round(v["acc"], 3) for sc, v in res.items()}, **diag,
                            "bytes_cum": int(bytes_cum), "sec": round(time.time() - tr0, 2)})
            if verbose:
                print(f"  r{r:3d} {history[-1]}", flush=True)

    if on_final is not None:
        on_final(model)

    # ---------- đánh giá cuối
    per_client = []
    if spec.aggregate == "none":
        finals = [eval_scenarios(m, test, spec.force_modality) for m in local_models]
        final = {sc: {k: float(np.mean([f[0][sc][k] for f in finals])) for k in ("acc", "macro_f1")}
                 for sc in SCENARIOS}
    else:
        res, per_class = eval_scenarios(model, test, spec.force_modality)
        final = res
    for k, c in enumerate(split["clients"]):
        # client được chấm theo modality THẬT nó có lúc dùng model (không theo tuỳ chọn của phương pháp)
        sc = scenario_of(client_modalities(c, R))
        y = train.yp[torch.tensor(c["indices"], device=device)].cpu().numpy()
        p = np.bincount(y, minlength=C) / max(len(y), 1)
        pc = eval_scenarios(local_models[k], test, spec.force_modality)[1] if spec.aggregate == "none" else per_class
        per_client.append({"id": c["id"], "n": int(len(y)), "scenario": sc, "acc": round(float(p @ pc[sc]), 3)})
    full_c = [x["acc"] for x in per_client if x["scenario"] == "full"]
    miss_c = [x["acc"] for x in per_client if x["scenario"] != "full"]
    gap = float(np.mean(full_c) - np.mean(miss_c)) if full_c and miss_c else None

    return {
        "scenario": cfg.get("scenario", {}).get("id", "default"),
        "method": method, "seed": seed, "rounds": R, "rq": spec.rq,
        "synthetic": bool(getattr(train, "synthetic", False)),
        "params_trainable": P, "bytes_total": int(bytes_cum), "bytes_one_time": int(one_time_bytes),
        "final": {sc: {k: round(v, 3) for k, v in d.items()} for sc, d in final.items()},
        "per_client": per_client, "gap": None if gap is None else round(gap, 3),
        "missing_mean_acc": round(float(np.mean(miss_c)), 3) if miss_c else None,
        "history": history, "t0": t0, "time_s": round(time.time() - t_start, 1),
        "device": device, "eval_on": eval_on,
        "metric": "micro_f1" if train.multilabel else "accuracy",
    }
