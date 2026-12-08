"""D5: đo thời gian MỘT round FedAvg trên dữ liệu giả có kích thước thật, để ước tính ngân sách tính toán.

Không phải kết quả thí nghiệm. Dữ liệu là vector ngẫu nhiên có cài tín hiệu lớp yếu, chỉ để
(1) đo thời gian, (2) kiểm tra end-to-end: split → mask → train → gộp → chấm điểm chạy được.

  python scripts/benchmark_round.py --rounds 3 --out results/benchmark_cpu.json
"""

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from mmfl.data.splits import client_modalities, make_split
from mmfl.eval.metrics import comm_bytes_per_round, evaluate_all
from mmfl.models.reference import AdapterFusion, count_params, modality_dropout
from mmfl.utils.config import load_config


def class_centers(num_classes, dim=512, seed=123):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(num_classes, dim, generator=g), torch.randn(num_classes, dim, generator=g)


def synthetic_feats(n, centers, signal=0.6, seed=0):
    # train và test PHẢI dùng chung tâm lớp (lỗi ở lần chạy đầu: mỗi tập tự sinh tâm riêng → acc ≈ 1%)
    ci, ct = centers
    num_classes, dim = ci.shape
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    img = signal * ci[y] + torch.randn(n, dim, generator=g)
    txt = signal * ct[y] + torch.randn(n, dim, generator=g)
    img, txt = [torch.nn.functional.normalize(x, dim=1) for x in (img, txt)]
    return img, txt, y


def local_train(model, img, txt, y, mask_row, epochs, bs, lr, p_drop, g):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(y)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            m = mask_row.expand(len(b), 2)
            m = modality_dropout(m, p_drop, g)
            loss = torch.nn.functional.cross_entropy(model(img[b], txt[b], m), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp/K2.yaml")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n_train", type=int, default=67_988)
    ap.add_argument("--p_drop", type=float, default=0.3)
    ap.add_argument("--signal", type=float, default=0.2, help="độ mạnh tín hiệu lớp trong dữ liệu giả")
    ap.add_argument("--t0", type=int, default=None, help="ghi đè schedule.text_from_round (thử kịch bản N)")
    ap.add_argument("--out", default="results/benchmark_cpu.json")
    a = ap.parse_args()

    torch.set_num_threads(torch.get_num_threads())
    cfg = load_config(a.config, {"schedule.text_from_round": a.t0} if a.t0 is not None else None)
    C = 101
    centers = class_centers(C)
    img, txt, y = synthetic_feats(a.n_train, centers, a.signal, seed=0)
    timg, ttxt, ty = synthetic_feats(5000, centers, a.signal, seed=1)
    split = make_split(cfg, y.numpy(), seed=0)
    g = torch.Generator().manual_seed(0)
    glob = AdapterFusion(C)
    P = count_params(glob)
    times, hist = [], []
    for r in range(1, a.rounds + 1):
        t0 = time.perf_counter()
        states, sizes = [], []
        for c in split["clients"]:
            hi, ht = client_modalities(c, r)
            idx = torch.tensor(c["indices"])
            local = copy.deepcopy(glob)
            mrow = torch.tensor([[float(hi), float(ht)]])
            local_train(local, img[idx], txt[idx], y[idx], mrow, cfg["fl"]["local_epochs"],
                        cfg["train"]["batch_size"], cfg["train"]["lr"], a.p_drop, g)
            states.append(local.state_dict())
            sizes.append(len(idx))
        tot = sum(sizes)
        glob.load_state_dict({k: sum(s[k] * (n / tot) for s, n in zip(states, sizes)) for k in states[0]})
        times.append(time.perf_counter() - t0)
        loader = [(timg[i:i + 1024], ttxt[i:i + 1024], ty[i:i + 1024]) for i in range(0, 5000, 1024)]
        ev = evaluate_all(glob, loader)
        hist.append({k: round(v["acc"], 2) for k, v in ev.items()})
        print(f"round {r}: {times[-1]:.1f}s  acc {hist[-1]}")

    sec = float(np.median(times))
    k = cfg["fl"]["num_clients"]
    out = {
        "machine": f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} luồng CPU, không GPU",
        "torch": torch.__version__,
        "n_train": a.n_train, "clients": k, "local_epochs": cfg["fl"]["local_epochs"],
        "batch_size": cfg["train"]["batch_size"], "params": P,
        "bytes_per_round_all_params": comm_bytes_per_round(P, k),
        "sec_per_round_median": round(sec, 2),
        "sec_per_round_all": [round(t, 2) for t in times],
        "smoke_test_acc_on_fake_data": hist,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
