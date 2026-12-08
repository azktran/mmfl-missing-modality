"""Gom kết quả (results/runs.jsonl) thành bảng cho từng RQ (I8).

  python scripts/make_table.py results/runs.jsonl --outdir results/tables
Sinh: summary.md (mọi bảng, đọc nhanh) + main.tex (bảng chính RQ1 cho bài). Ô = trung bình ± độ lệch chuẩn qua seed.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from mmfl.eval.metrics import drop, fmt, retention, rounds_to_threshold

TEMPLATE = Path(__file__).resolve().parents[1] / "results" / "main_table_template.tex"
ORDER = ["centralized", "local", "uni_image", "uni_text", "fedavg", "fedprox", "pmcmfl", "adapter",
         "adapter_p0.1", "adapter_p0.5", "adapter_nodrop", "adapter_noadapter", "meta_adapter",
         "retrain", "naive", "ad_extend"]
MISSING_SCEN = {"K4": "text_only"}  # K4 thiếu ảnh; còn lại thiếu chữ (K5 lẫn lộn: báo cả hai)


def group(runs):
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["scenario"], r["method"])].append(r)
    return g


def acc(rs, sc, metric="acc"):
    return [r["final"][sc][metric] for r in rs]


def sort_methods(ms):
    return sorted(ms, key=lambda m: ORDER.index(m) if m in ORDER else 99)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def rq1_rows(g, scen, metric="acc"):
    rows = []
    miss = MISSING_SCEN.get(scen, "image_only")
    for m in sort_methods({m for s, m in g if s == scen}):
        rs = g[(scen, m)]
        full, mi = acc(rs, "full", metric), acc(rs, miss, metric)
        rows.append([m, fmt(full), fmt(acc(rs, "image_only", metric)), fmt(acc(rs, "text_only", metric)),
                     fmt([drop(a, b) for a, b in zip(full, mi)]), fmt([retention(a, b) for a, b in zip(full, mi)]),
                     fmt([r["gap"] for r in rs if r["gap"] is not None]), len(rs)])
    return rows


def thr_round(r, frac=0.95, after=0):
    h = [(x["round"], x["full"]) for x in r["history"] if x["round"] >= after]
    return rounds_to_threshold(h, frac)


def comm_rows(g, scen="K2"):
    rows = []
    for m in sort_methods({m for s, m in g if s == scen}):
        rs = g[(scen, m)]
        if not rs[0]["history"]:
            continue
        rr = [thr_round(r) for r in rs]
        per_round = [r["bytes_total"] / max(r["rounds"], 1) / 1e6 for r in rs]
        mb_thr = [(t * pr) if t else None for t, pr in zip(rr, per_round)]
        rows.append([m, f"{rs[0]['params_trainable']:,}", fmt(per_round, 2), fmt([x for x in rr if x]),
                     fmt([x for x in mb_thr if x], 1)])
    return rows


def new_modality_rows(g, scen):
    rows = []
    for m in sort_methods({m for s, m in g if s == scen}):
        rs = g[(scen, m)]
        t0 = rs[0]["t0"]

        def at(r, k, sc="full"):
            h = {x["round"]: x[sc] for x in r["history"]}
            return h.get(k)
        before = [at(r, t0 - 1, "image_only") for r in rs]
        after = [at(r, t0 + 1, "image_only") for r in rs]
        rows.append([m, fmt([x for x in before if x is not None]), fmt([x for x in after if x is not None]),
                     fmt(acc(rs, "full")), fmt(acc(rs, "image_only")),
                     fmt([x - t0 for x in (thr_round(r, after=t0) for r in rs) if x]),
                     fmt([r["gap"] for r in rs if r["gap"] is not None])])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--outdir", default="results/tables")
    ap.add_argument("--metric", default="acc", choices=["acc", "macro_f1"])
    a = ap.parse_args()
    allruns = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
    tune = [r for r in allruns if r.get("eval_on") == "val" or r.get("plan_overrides")]
    runs = [r for r in allruns if r not in tune]   # bảng chính chỉ dùng cấu hình mặc định, chấm trên test
    g = group(runs)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    synth = any(r.get("synthetic") for r in runs)
    H = ["Phương pháp", "Full", "Ảnh-only", "Chữ-only", "Drop ↓", "Ret ↑", "Gap ↓", "n seed"]
    parts = [f"# Kết quả ({a.metric}, %, trung bình ± độ lệch chuẩn qua seed)\n"]
    if synth:
        parts.append("> **CẢNH BÁO: embedding GIẢ — chỉ kiểm tra code, KHÔNG dùng cho bài.**\n")
    for scen in ["K2", "K0", "K1", "K3", "K4", "K5", "K6", "K7", "K8"]:
        if any(s == scen for s, _ in g):
            parts += [f"\n## {scen}\n", md_table(H, rq1_rows(g, scen, a.metric))]
    if tune:
        parts += ["\n## Chỉnh siêu tham số (chấm trên VALIDATION, K2, seed 0)\n", md_table(
            ["Phương pháp", "Ghi đè", "Full", "Ảnh-only"],
            [[r["method"], r.get("plan_overrides", ""), f"{r['final']['full']['acc']:.1f}",
              f"{r['final']['image_only']['acc']:.1f}"] for r in tune])]
    parts += ["\n## RQ2 · Chi phí truyền (K2)\n",
              md_table(["Phương pháp", "Tham số train", "MB/round", "Round tới 95%", "MB tới 95%"], comm_rows(g))]
    for scen in ["N1", "N2", "N3"]:
        if any(s == scen for s, _ in g):
            parts += [f"\n## RQ6 · {scen}\n", md_table(
                ["Phương pháp", "Ảnh-only tại T0−1", "Ảnh-only tại T0+1", "Full cuối", "Ảnh-only cuối",
                 "Số round sau T0 tới 95%", "Gap"], new_modality_rows(g, scen))]
    (out / "summary.md").write_text("\n".join(parts) + "\n", encoding="utf-8")

    rows = rq1_rows(g, "K2", a.metric)
    tex_rows = [f"{r[0].replace('_', '-')} & " + " & ".join(c.replace("±", r"$\pm$") for c in r[1:6]) + r" \\"
                for r in rows]
    tex = TEMPLATE.read_text(encoding="utf-8").replace("%% ROWS", "\n".join(tex_rows))
    if synth:
        tex = "% CẢNH BÁO: số liệu từ embedding GIẢ — không dùng cho bài\n" + tex
    (out / "main.tex").write_text(tex, encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8")[:3000])


if __name__ == "__main__":
    main()
