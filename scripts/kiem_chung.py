"""Phép kiểm cho từng mục trong "Kế hoạch kiểm chứng" (doc chia việc cho 4 thành viên).

Mỗi mục trong doc ghi "Đạt khi ...". Script này biến câu đó thành phép thử chạy được: dựng đầu vào
nhỏ mà ta BIẾT TRƯỚC đáp án, đưa qua đúng hàm trong code, rồi so. Không cần GPU, không cần dữ liệu thật
(trừ vài phép đọc results/runs.jsonl có sẵn trong repo). Mỗi phép in ĐẠT / KHÔNG ĐẠT kèm con số đo được.

  python scripts/kiem_chung.py --list          # liệt kê các phép kiểm
  python scripts/kiem_chung.py adapter         # chạy một phép
  python scripts/kiem_chung.py all             # chạy hết

Cách tự thử script có bắt được lỗi thật không: sửa tạm một dòng trong code (vd bỏ nn.init.zeros_
trong reference.py), chạy lại phép tương ứng, phải thấy KHÔNG ĐẠT; rồi `git checkout -- <file>`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mmfl.data.features import FeatureSet, load_features, synthetic_features  # noqa: E402
from mmfl.data.splits import client_modalities, make_split, split_key  # noqa: E402
from mmfl.eval.metrics import SCENARIOS, rounds_to_threshold  # noqa: E402
from mmfl.fl import simulator as sim  # noqa: E402
from mmfl.methods.registry import get_method  # noqa: E402
from mmfl.models.reference import AdapterFusion, ResidualAdapter, count_params, modality_dropout  # noqa: E402
from mmfl.utils.config import load_config  # noqa: E402

CHECKS = {}
ADAPTER_PARAMS = 512 * 64 + 64 + 64 * 512 + 512  # = 66.112


def check(name, owner, desc):
    def deco(fn):
        CHECKS[name] = (owner, desc, fn)
        return fn
    return deco


class Report:
    def __init__(self):
        self.rows = []

    def __call__(self, ok, what, detail=""):
        self.rows.append((bool(ok), what, detail))


def fake_labels(n=3000, c=10, seed=0):
    return np.random.default_rng(seed).integers(0, c, n)


def cfg_of(sid, **over):
    return load_config(ROOT / "configs" / "exp" / f"{sid}.yaml", over)


# ============================================================ A — mô hình và phương pháp

@check("tham_so", "A", "Số tham số 421.093 (có adapter) và 288.869 (không adapter)")
def _(r):
    a = count_params(AdapterFusion(101, use_adapters=True))
    b = count_params(AdapterFusion(101, use_adapters=False))
    r(a == 421_093, "có adapter", f"đếm được {a:,}")
    r(b == 288_869, "không adapter", f"đếm được {b:,}")
    r(a - b == 2 * ADAPTER_PARAMS, "chênh lệch = đúng 2 adapter", f"{a - b:,} = 2 × {ADAPTER_PARAMS:,}")


@check("adapter", "A", "Adapter = x + up(ReLU(down x)), 512→64→512, W↑ = 0 khi near_identity")
def _(r):
    torch.manual_seed(0)
    ad = ResidualAdapter(512, 64, near_identity=True)
    r(tuple(ad.down.weight.shape) == (64, 512) and tuple(ad.up.weight.shape) == (512, 64),
      "kích thước 512 → 64 → 512", f"down {tuple(ad.down.weight.shape)}, up {tuple(ad.up.weight.shape)}")
    r(ad.up.weight.abs().max() == 0 and ad.up.bias.abs().max() == 0, "lớp up khởi tạo bằng 0",
      f"max|W↑| = {ad.up.weight.abs().max().item():g}")
    r(ad.down.weight.std() > 0, "lớp down vẫn khởi tạo ngẫu nhiên", f"std(W↓) = {ad.down.weight.std().item():.4f}")
    x = torch.randn(32, 512)
    r(torch.equal(ad(x), x), "lúc khởi tạo, adapter trả lại đúng x (không làm gì)",
      f"max|A(x) − x| = {(ad(x) - x).abs().max().item():g}")
    with torch.no_grad():
        ad.up.weight.normal_()
        ad.up.bias.normal_()
    manual = x + (torch.relu(x @ ad.down.weight.T + ad.down.bias) @ ad.up.weight.T + ad.up.bias)
    r(torch.allclose(ad(x), manual, atol=1e-5), "công thức tự tính tay khớp với code",
      f"max chênh = {(ad(x) - manual).abs().max().item():.2e}")
    ad2 = ResidualAdapter(512, 64, near_identity=False)
    r(not torch.allclose(ad2(x), x), "near_identity=False (Naive) thì KHÔNG còn là đồng nhất",
      f"max|A(x) − x| = {(ad2(x) - x).abs().max().item():.3f}")


@check("dropout", "A", "Modality dropout: chỉ mẫu đủ hai modality, chỉ lúc train, không giấu cả hai")
def _(r):
    g = torch.Generator().manual_seed(0)
    n = 200_000
    full = torch.ones(n, 2)
    part = torch.tensor([[1.0, 0.0], [0.0, 1.0]]).repeat(n // 2, 1)
    out = modality_dropout(full, 1.0, g)
    r((out.sum(1) == 1).all(), "p = 1: mẫu đủ hai → luôn mất đúng một", f"{int((out.sum(1) == 1).sum()):,}/{n:,}")
    r((out.sum(1) > 0).all(), "không mẫu nào bị giấu cả hai", f"số mẫu mất cả hai = {int((out.sum(1) == 0).sum())}")
    r(torch.equal(modality_dropout(part, 1.0, g), part), "mẫu chỉ có một modality → không bị đụng tới", "")
    out = modality_dropout(full, 0.3, g)
    rate = (out.sum(1) == 1).float().mean().item()
    img_share = ((out[:, 0] == 0).sum() / max((out.sum(1) == 1).sum(), 1)).item()
    r(abs(rate - 0.3) < 0.01, "p = 0,3: tỉ lệ mẫu bị giấu ≈ 0,3", f"đo được {rate:.3f}")
    r(abs(img_share - 0.5) < 0.02, "giấu ảnh và giấu chữ chia đều", f"tỉ lệ giấu ảnh {img_share:.3f}")
    r(torch.equal(modality_dropout(full, 0.0, g), full), "p = 0: không đổi gì", "")
    src = inspect.getsource(sim.predict) + inspect.getsource(sim.eval_scenarios) + inspect.getsource(sim._eval_multilabel)
    r("modality_dropout" not in src, "hàm chấm điểm không gọi dropout (chỉ lúc train)",
      "dropout chỉ xuất hiện trong local_train và _fomaml_step")


@check("gop", "A", "Gộp theo modality: client thiếu chữ không gửi và không được tính vào adapter chữ")
def _(r):
    spec = get_method("ad_extend")
    model = AdapterFusion(101)
    sizes = [100, 300, 600]
    mods = [(True, True), (True, False), (True, True)]  # client 1 chỉ có ảnh
    states = [{k: torch.full_like(v, float(i + 1)) for k, v in model.state_dict().items()} for i in range(3)]
    sim.aggregate(model, states, sizes, mods, spec)
    sd = model.state_dict()
    want_txt = (1 * 100 + 3 * 600) / 700
    want_all = (1 * 100 + 2 * 300 + 3 * 600) / 1000
    got_txt = sd["txt_adapter.up.weight"].mean().item()
    got_img = sd["img_adapter.up.weight"].mean().item()
    got_fus = sd["fusion.0.weight"].mean().item()
    r(abs(got_txt - want_txt) < 1e-5, "adapter chữ = trung bình CHỈ trên client có chữ (theo số mẫu)",
      f"code {got_txt:.4f}, tính tay (1·100 + 3·600)/700 = {want_txt:.4f}")
    r(abs(got_img - want_all) < 1e-5, "adapter ảnh = trung bình trên cả 3 client (theo số mẫu)",
      f"code {got_img:.4f}, tính tay = {want_all:.4f}")
    r(abs(got_fus - want_all) < 1e-5, "fusion/head = trung bình trên cả 3 client", f"code {got_fus:.4f}")
    plain = AdapterFusion(101)
    sim.aggregate(plain, states, sizes, mods, get_method("fedavg"))
    r(abs(plain.state_dict()["txt_adapter.up.weight"].mean().item() - want_all) < 1e-5,
      "FedAvg thường (không theo modality): adapter chữ lấy TB cả 3 client", "")
    up_img = sim.upload_params(AdapterFusion(101), (True, False), spec)
    up_full = sim.upload_params(AdapterFusion(101), (True, True), spec)
    r(up_full - up_img == ADAPTER_PARAMS, "client chỉ có ảnh gửi ít hơn đúng một adapter chữ",
      f"đủ: {up_full:,} · chỉ ảnh: {up_img:,} · chênh {up_full - up_img:,}")


@check("phuong_phap", "A", "Bốn cách thêm chữ: Retrain / Naive / Meta-Adapter / AD-extend")
def _(r):
    cfg = {"method": {"p_drop": 0.5}}
    rt, nv, ad, ma = (get_method(m, cfg) for m in ("retrain", "naive", "ad_extend", "meta_adapter"))
    r(rt.reinit_at_t0, "Retrain có cờ khởi tạo lại tại T0", "")
    r(nv.p_drop == 0 and not nv.txt_near_identity, "Naive: p = 0, adapter chữ khởi tạo ngẫu nhiên",
      f"p = {nv.p_drop}, near_identity = {nv.txt_near_identity}")
    r(ad.p_drop == 0.5 and ad.txt_near_identity and not ad.reinit_at_t0,
      "AD-extend: adapter chữ gần đồng nhất, có dropout (p chọn = 0,5), không khởi tạo lại",
      f"p = {ad.p_drop}, near_identity = {ad.txt_near_identity}")
    r(ma.meta, "Meta-Adapter bật bước meta (FOMAML)", "")
    m_ad = sim.build_model(ad, 101, 0)
    m_nv = sim.build_model(nv, 101, 0)
    r(m_ad.txt_adapter.up.weight.abs().max() == 0, "mô hình AD-extend dựng ra có W↑ chữ = 0", "")
    r(m_nv.txt_adapter.up.weight.abs().max() > 0, "mô hình Naive dựng ra có W↑ chữ ≠ 0",
      f"max|W↑| = {m_nv.txt_adapter.up.weight.abs().max().item():.3f}")

    # chạy thật một mô phỏng nhỏ và đếm số lần mô hình được dựng lại
    calls = []
    orig = sim.build_model

    def spy(spec, c, seed, dim=512):
        calls.append(seed)
        return orig(spec, c, seed, dim)

    y = fake_labels(1500, 10)
    tr, te = synthetic_features(y, fake_labels(300, 10, 1), 10)
    base = cfg_of("N1", **{"fl.rounds": 4, "schedule.text_from_round": 3})
    split = make_split(base, y, 0)
    sim.build_model = spy
    try:
        for name in ("retrain", "ad_extend", "naive"):
            calls.clear()
            sim.run(base, split, tr, te, name)
            n = len(calls)
            want = 2 if name == "retrain" else 1
            r(n == want, f"{name}: số lần dựng mô hình trong 4 round (T0 = 3)",
              f"{n} lần{' (đầu + lúc T0, seed + 999)' if n == 2 else ''}")
    finally:
        sim.build_model = orig


@check("loi_cu", "A", "Sáu lỗi đã sửa ở chặng 3 không quay lại")
def _(r):
    ign = subprocess.run(["git", "check-ignore", "src/mmfl/data/splits.py", "src/mmfl/data/features.py"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tracked = subprocess.run(["git", "ls-files", "src/mmfl/data"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    r(not ign and len(tracked) >= 3, "1. .gitignore không còn chặn src/mmfl/data", f"git đang theo dõi {len(tracked)} file")

    y = fake_labels(1500, 10)
    tr, te = synthetic_features(y, fake_labels(300, 10, 1), 10)
    cfg = cfg_of("K2", **{"fl.rounds": 3})
    split = make_split(cfg, y, 0)
    res = sim.run(cfg, split, tr, te, "centralized")
    h = [x["full"] for x in res["history"]]
    r(h[-1] > 20, "2. Centralized có học (vượt xa mức đoán 10%)", f"full theo round: {h}")

    torch.manual_seed(0)
    m = AdapterFusion(10)
    scr = FeatureSet(te.img, te.txt[torch.randperm(len(te))], te.y, 10)
    same = torch.equal(sim.predict(m, te, "full", force="image"), sim.predict(m, scr, "full", force="image"))
    r(same, "3. Uni-ảnh: xáo trộn chữ không đổi dự đoán (mask chữ bị ép = 0)", "")

    keys = {sid: split_key(cfg_of(sid)) for sid in [f"K{i}" for i in range(9)] + ["N1", "N2", "N3"]}
    dup = len(keys) - len(set(keys.values()))
    r(dup == 0,
      "4. Mỗi kịch bản có khoá split riêng", f"{len(set(keys.values()))} khoá khác nhau / {len(keys)} kịch bản")

    leak = []
    for sid in [f"K{i}" for i in range(9)]:
        sp = make_split(cfg_of(sid), y, 0)
        leak += [c["text_from_round"] for c in sp["clients"] if c["text_from_round"] not in (0, None)]
    r(not leak, "5. Kịch bản K không có client nào 'chữ đến muộn'", f"giá trị T0 lạ: {leak or 'không có'}")

    yy = np.repeat(np.arange(10), 400)
    a, b = synthetic_features(yy, yy, 10)
    ma = torch.stack([a.img[a.y == k].mean(0) for k in range(10)])
    mb = torch.stack([b.img[b.y == k].mean(0) for k in range(10)])
    cos = torch.nn.functional.cosine_similarity(ma[:, None], mb[None], dim=2)
    diag, off = cos.diag().mean().item(), (cos.sum() - cos.diag().sum()).item() / 90
    r(diag > 0.5 and abs(off) < 0.1, "6. Dữ liệu giả: train và test cùng tâm lớp",
      f"cos cùng lớp {diag:.2f}, khác lớp {off:.2f}")


# ============================================================ B — thiết kế thí nghiệm

EXPECT = {  # Bảng 1 của bài: (modality thiếu, số client bị ảnh hưởng /10, chia nhãn, T0)
    "K0": ("-", 0, "a0.5", 0), "K1": ("text", 3, "a0.5", 0), "K2": ("text", 5, "a0.5", 0),
    "K3": ("text", 7, "a0.5", 0), "K4": ("image", 5, "a0.5", 0), "K5": ("mixed", 5, "a0.5", 0),
    "K6": ("text", 5, "a0.1", 0), "K7": ("text", 5, "a1.0", 0), "K8": ("text", 5, "iid", 0),
    "N1": ("text mới", 5, "a0.5", 25), "N2": ("text mới", 2, "a0.5", 25), "N3": ("text mới", 8, "a0.5", 25),
}


@check("kich_ban", "B", "12 kịch bản dựng ra đúng Bảng 1 của bài")
def _(r):
    y = fake_labels()
    for sid, (mod, n_aff, lab, t0) in EXPECT.items():
        cfg = cfg_of(sid)
        lab_got = "iid" if cfg["fl"]["partition"] == "iid" else f"a{cfg['fl']['alpha']}"
        bad = []
        for seed in (0, 1, 2):
            sp = make_split(cfg, y, seed)
            cl = sp["clients"]
            if t0:
                before = [client_modalities(c, t0 - 1) for c in cl]
                after = [client_modalities(c, t0) for c in cl]
                got = sum(a[1] for a in after)
                if any(b[1] for b in before) or got != n_aff or not all(a[0] for a in after):
                    bad.append(seed)
            else:
                miss = [c["missing"] for c in cl if c["missing"]]
                kinds = {m[0] for m in miss}
                want_kinds = {"text", "image"} if mod == "mixed" else ({mod} if mod != "-" else set())
                if len(miss) != n_aff or kinds != want_kinds:
                    bad.append(seed)
        t0_got = int((cfg.get("schedule") or {}).get("text_from_round") or 0)
        ok = not bad and lab_got == lab and t0_got == t0
        r(ok, f"{sid}: {mod}, {n_aff}/10 client, {lab}, T0 = {t0}",
          f"đọc config: {lab_got}, T0 = {t0_got}; sai ở seed {bad}" if not ok else "khớp ở cả 3 seed")


@check("cham_diem", "B", "Cách chấm: ba điều kiện test, Gap, số round đạt 95%")
def _(r):
    r(SCENARIOS == {"full": (1.0, 1.0), "image_only": (1.0, 0.0), "text_only": (0.0, 1.0)},
      "ba điều kiện test: full (1,1), chỉ ảnh (1,0), chỉ chữ (0,1)", str(SCENARIOS))
    y = fake_labels(400, 10)
    _, te = synthetic_features(y, y, 10)
    torch.manual_seed(0)
    m = AdapterFusion(10)
    scr = FeatureSet(te.img, te.txt[torch.randperm(len(te))], te.y, 10)
    r(torch.equal(sim.predict(m, te, "image_only"), sim.predict(m, scr, "image_only")),
      "chấm 'chỉ ảnh': đổi chữ không đổi kết quả → chữ thật sự bị che", "")
    hist = [(1, 10.0), (2, 60.0), (3, 95.5), (4, 98.0), (5, 100.0)]
    r(rounds_to_threshold(hist) == 3, "số round đạt 95% điểm cuối trên ví dụ tay", "95% × 100 = 95 → round 3")

    runs = [json.loads(x) for x in open(ROOT / "results/runs.jsonl", encoding="utf-8") if x.strip()]
    wrong = 0
    for x in runs:
        f = [c["acc"] for c in x["per_client"] if c["scenario"] == "full"]
        mi = [c["acc"] for c in x["per_client"] if c["scenario"] != "full"]
        g = round(float(np.mean(f) - np.mean(mi)), 3) if f and mi else None
        wrong += (g is None) != (x["gap"] is None) or (g is not None and abs(g - x["gap"]) > 0.002)
    r(wrong == 0, "Gap = TB client đủ − TB client thiếu, tính lại cho cả 122 lần chạy", f"{wrong} lần lệch")
    k2 = [x["final"] for x in runs if x["scenario"] == "K2" and x["method"] == "fedavg" and x["eval_on"] == "test"]
    got = tuple(round(float(np.mean([f[s]["acc"] for f in k2])), 1) for s in ("full", "image_only", "text_only"))
    r(got == (92.2, 69.3, 82.8) and len(k2) == 3, "tự tính lại K2 FedAvg-0 từ 3 seed", f"{got}, bài ghi (92.2, 69.3, 82.8)")


@check("validation", "B", "Tập test không được dùng ở bước chọn tham số")
def _(r):
    y = fake_labels()
    sp = make_split(cfg_of("K2"), y, 0)
    val = set(sp["val_indices"])
    cl = set(i for c in sp["clients"] for i in c["indices"])
    r(not (val & cl), "validation tách khỏi dữ liệu mọi client", f"giao nhau: {len(val & cl)} mẫu")
    r(abs(len(val) / len(y) - 0.1) < 0.01 and len(val | cl) == len(y), "validation ≈ 10% train, không mất mẫu",
      f"{len(val)}/{len(y)}")
    runs = [json.loads(x) for x in open(ROOT / "results/runs.jsonl", encoding="utf-8") if x.strip()]
    tune = [x for x in runs if x["rq"] == "tune"]
    r(tune and all(x["eval_on"] == "val" for x in tune), "mọi lần chạy chọn tham số đều chấm trên validation",
      f"{len(tune)} lần tune")

    def choose(path):
        out = subprocess.run([sys.executable, "scripts/choose_hparams.py", str(path)], cwd=ROOT,
                             capture_output=True, text=True).stdout
        return [ln for ln in out.splitlines() if ln.startswith("CHỌN")]

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "runs_test_bi_pha.jsonl"
        rng = np.random.default_rng(0)
        with open(p, "w", encoding="utf-8") as f:
            for x in runs:
                if x["eval_on"] == "test":  # phá toàn bộ điểm test
                    for s in x["final"].values():
                        s["acc"] = float(rng.uniform(0, 100))
                f.write(json.dumps(x) + "\n")
        a, b = choose(ROOT / "results/runs.jsonl"), choose(p)
    r(a and a == b, "phá hết điểm test mà kết quả chọn tham số không đổi", f"gốc {a} · sau khi phá {b}")


# ============================================================ C — nhiều nhãn

@check("nhieu_nhan", "C", "MM-IMDb: BCE, ngưỡng logit > 0, micro-F1, nhãn chính = thể loại đầu tiên")
def _(r):
    torch.manual_seed(0)
    logits = torch.randn(50, 23)
    y = (torch.rand(50, 23) < 0.2).float()
    s = torch.sigmoid(logits)
    bce = -(y * torch.log(s) + (1 - y) * torch.log(1 - s)).mean()
    r(abs(sim.task_loss(logits, y).item() - bce.item()) < 1e-5, "loss = binary cross-entropy trên 23 thể loại",
      f"code {sim.task_loss(logits, y).item():.5f}, tính tay {bce.item():.5f}")

    class Fixed(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, img, txt, mask):
            return self.out[: len(img)]

    ds = FeatureSet(torch.zeros(50, 512), torch.zeros(50, 512), y, 23)
    pred = sim.predict(Fixed(logits), ds, "full")
    r(torch.equal(pred, (logits > 0).float()), "dự đoán một thể loại khi logit > 0", "")
    res, _ = sim._eval_multilabel(Fixed(logits), ds)
    p = (logits > 0).float()
    tp, fp, fn = (p * y).sum().item(), (p * (1 - y)).sum().item(), ((1 - p) * y).sum().item()
    micro = 100 * 2 * tp / (2 * tp + fp + fn)
    r(abs(res["full"]["acc"] - micro) < 1e-6, "micro-F1 = 2TP / (2TP + FP + FN), gộp mọi thể loại",
      f"code {res['full']['acc']:.3f}, tính tay {micro:.3f} (TP {tp:.0f}, FP {fp:.0f}, FN {fn:.0f})")

    with tempfile.TemporaryDirectory() as d:
        root, out = Path(d) / "mmimdb", Path(d) / "meta"
        (root / "dataset").mkdir(parents=True)
        movies = {"m1": (["Foo", "Comedy", "Drama"], ["plot 1"]), "m2": (["Horror"], ["plot 2"]),
                  "m3": (["Drama"], []), "m4": (["Action", "Sci-Fi"], ["plot 4"])}
        for k, (g, pl) in movies.items():
            (root / "dataset" / f"{k}.json").write_text(json.dumps({"genres": g, "plot": pl}))
        (root / "split.json").write_text(json.dumps({"train": ["m1", "m2", "m3"], "dev": [], "test": ["m4"]}))
        subprocess.run([sys.executable, "scripts/prepare_mmimdb.py", "--root", str(root), "--out", str(out)],
                       cwd=ROOT, check=True, capture_output=True)
        names = json.loads((out / "train_names.json").read_text())
        yp = np.load(out / "train_yprimary.npy").tolist()
        genres = json.loads((out / "classes.json").read_text())
        r(names == ["m1", "m2"], "bỏ phim không có cốt truyện (m3)", f"giữ lại {names}")
        r([genres[i] for i in yp] == ["Comedy", "Horror"],
          "nhãn chính = thể loại ĐẦU TIÊN thuộc 23 lớp (m1: Foo bị bỏ qua → Comedy, không phải Drama)",
          f"{[genres[i] for i in yp]}")
        ytr = np.load(out / "train_y.npy")
        r(ytr.shape[1] == 23 and ytr[0].sum() == 2, "nhãn là véc-tơ 0/1 dài 23 (m1 có 2 thể loại)", f"{ytr.shape}")
        for sp in ("train", "test"):
            n = len(json.loads((out / f"{sp}_names.json").read_text()))
            np.save(out / f"{sp}_img.npy", np.zeros((n, 512), np.float16))
            np.save(out / f"{sp}_txt.npy", np.zeros((n, 512), np.float16))
        fs = load_features(out, "train")
        r(fs.yp.tolist() == yp, "khi nạp dữ liệu, client được chia theo nhãn chính này (không phải argmax)",
          f"yp = {fs.yp.tolist()}, argmax = {fs.y.argmax(1).tolist()}")


# ============================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=["all"])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (o, d, _) in CHECKS.items():
            print(f"  [{o}] {k:<12} {d}")
        return
    names = list(CHECKS) if "all" in a.names else a.names
    fails = 0
    for n in names:
        if n not in CHECKS:
            raise SystemExit(f"Không có phép kiểm '{n}'. Xem --list")
        owner, desc, fn = CHECKS[n]
        rep = Report()
        print(f"\n== [{owner}] {n}: {desc}")
        try:
            fn(rep)
        except Exception as e:  # lỗi khi chạy cũng là KHÔNG ĐẠT
            rep(False, "phép kiểm bị lỗi khi chạy", f"{type(e).__name__}: {e}")
        for ok, what, detail in rep.rows:
            print(f"  {'✓' if ok else '✗'} {what}" + (f"  —  {detail}" if detail else ""))
        bad = sum(not ok for ok, _, _ in rep.rows)
        fails += bad > 0
        print(f"  => {n}: {'ĐẠT' if not bad else f'KHÔNG ĐẠT ({bad} ý sai)'}")
    print(f"\nTỔNG: {len(names) - fails}/{len(names)} phép ĐẠT")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
