"""Tóm tắt hai thí nghiệm bổ sung (18/12/2026).

  python scripts/analyze_extra.py leak    results/text_leak/runs.jsonl      # xoá tên món khỏi chữ Food-101
  python scripts/analyze_extra.py unimod  results/mmimdb/runs_unimodal.jsonl  # độ mạnh ảnh / chữ trên MM-IMDb
So với kết quả gốc trong results/runs.jsonl và results/mmimdb/runs.jsonl, theo từng seed.
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    p = Path(p)
    return [json.loads(l) for l in open(p if p.is_absolute() else ROOT / p, encoding="utf-8") if l.strip()]


def by_seed(runs, sc, m, key):
    d = {x["seed"]: x["final"][key]["acc"] for x in runs if x["scenario"] == sc and x["method"] == m
         and x["eval_on"] == "test" and not x.get("text_corrupt")}
    return d


def fmt(d):
    return " ".join(f"{d[s]:5.1f}" for s in sorted(d)) + f"  | TB {st.mean(d.values()):5.1f}" if d else "—"


def leak(path):
    new, old = load(path), load("results/runs.jsonl")
    print("Food-101 · chữ gốc so với chữ đã xoá tên món (từng seed, rồi trung bình)\n")
    for sc, m, key in [("K2", "uni_text", "text_only"), ("K2", "uni_image", "image_only"), ("K2", "fedavg", "full"),
                       ("K2", "fedavg", "image_only"), ("K2", "fedavg", "text_only"),
                       ("N3", "naive", "image_only"), ("N3", "ad_extend", "image_only"),
                       ("N3", "naive", "full"), ("N3", "ad_extend", "full")]:
        print(f"{sc} {m:10} {key:10} gốc: {fmt(by_seed(old, sc, m, key))}   xoá tên: {fmt(by_seed(new, sc, m, key))}")
    print("\nCâu hỏi chính: AD-extend − Naive (ảnh-only, N3)")
    for name, runs in (("gốc", old), ("xoá tên", new)):
        a, b = by_seed(runs, "N3", "ad_extend", "image_only"), by_seed(runs, "N3", "naive", "image_only")
        d = {s: a[s] - b[s] for s in a if s in b}
        if d:
            print(f"  {name:8}: " + " ".join(f"{v:+.2f}" for v in d.values()) + f"  TB {st.mean(d.values()):+.2f}")
    t, i = by_seed(new, "K2", "uni_text", "text_only"), by_seed(new, "K2", "uni_image", "image_only")
    if t and i:
        print(f"\nĐộ mạnh của chữ sau khi xoá tên: chữ − ảnh = {st.mean(t.values()) - st.mean(i.values()):+.1f} điểm "
              f"(gốc: 84,2 − 70,9 = +13,3)")


def unimod(path):
    new, old = load(path), load("results/mmimdb/runs.jsonl")
    i, t = by_seed(new, "K2", "uni_image", "image_only"), by_seed(new, "K2", "uni_text", "text_only")
    print("MM-IMDb K2 · mô hình FL chỉ một modality (micro-F1)")
    print("  chỉ ảnh:", fmt(i))
    print("  chỉ chữ:", fmt(t))
    if i and t:
        print(f"  chữ − ảnh = {st.mean(t.values()) - st.mean(i.values()):+.1f} điểm  (Food-101: 84,2 − 70,9 = +13,3 điểm accuracy)")
    print("  để đối chiếu, FedAvg-0 đa modality K2:", fmt(by_seed(old, "K2", "fedavg", "image_only")), "(ảnh) /",
          fmt(by_seed(old, "K2", "fedavg", "text_only")), "(chữ)")


if __name__ == "__main__":
    {"leak": leak, "unimod": unimod}[sys.argv[1]](sys.argv[2])
