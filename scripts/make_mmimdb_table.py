"""Bảng LaTeX (tiếng Anh) cho phần lặp lại trên MM-IMDb, sinh từ results/mmimdb/runs.jsonl.

  python scripts/make_mmimdb_table.py results/mmimdb/runs.jsonl --out paper/tables/mmimdb.tex
Chỉ số: micro-F1 (khóa `acc`). Mỗi ô: trung bình ± độ lệch chuẩn (ddof=1) qua 3 seed.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_paper_tables import NAME, cell, ms  # noqa: E402

from mmfl.eval.metrics import rounds_to_threshold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out", default="paper/tables/mmimdb.tex")
    a = ap.parse_args()
    runs = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
    runs = [r for r in runs if not (r.get("eval_on") == "val" or r.get("plan_overrides"))]
    if any(r.get("synthetic") for r in runs):
        raise SystemExit("runs.jsonl chứa kết quả embedding GIẢ — không sinh bảng cho bài")
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["scenario"], r["method"])].append(r)
    F = lambda rs, sc="full": [r["final"][sc]["acc"] for r in rs]  # noqa: E731

    top = []
    for scen, meths in (("K0", ("fedavg", "adapter")),
                        ("K2", ("fedavg", "adapter", "adapter_nodrop", "adapter_noadapter"))):
        meths = [m for m in meths if g[(scen, m)]]
        for i, m in enumerate(meths):
            rs = g[(scen, m)]
            top.append(" & ".join([f"\\multirow{{{len(meths)}}}{{*}}{{{scen}}}" if i == 0 else "", NAME[m],
                                   cell(F(rs)), cell(F(rs, "image_only")), cell(F(rs, "text_only"))]) + " \\\\")
        top.append("\\midrule")
    top = top[:-1]

    bot = []
    for scen in ("N1", "N3"):
        meths = [m for m in ("retrain", "naive", "ad_extend") if g[(scen, m)]]
        for i, m in enumerate(meths):
            rs = g[(scen, m)]
            t0 = rs[0]["t0"]
            at = lambda r, k: {h["round"]: h["image_only"] for h in r["history"]}.get(k)  # noqa: E731
            rec = [rounds_to_threshold([(h["round"], h["full"]) for h in r["history"] if h["round"] >= t0], 0.95)
                   for r in rs]
            bot.append(" & ".join([f"\\multirow{{{len(meths)}}}{{*}}{{{scen}}}" if i == 0 else "", NAME[m],
                                   cell([at(r, t0 + 1) for r in rs]), cell(F(rs)), cell(F(rs, "image_only")),
                                   cell([x - t0 for x in rec if x])]) + " \\\\")
        bot.append("\\midrule")
    bot = bot[:-1]

    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\caption{Replication on MM-IMDb (23 genres, multi-label; micro-F1, \\%, mean $\\pm$ s.d.\\ over 3 seeds; "
        "$p{=}0.3$ chosen on validation). Top: client-level missing text. Bottom: text added at $T_0{=}25$; "
        "image-only micro-F1 at $T_0{-}1$ is 54.9--55.0 for all methods.}",
        "\\label{tab:mmimdb}",
        "\\begin{tabular}{llccc}", "\\toprule",
        "Scen. & Method & Full & Image only & Text only \\\\", "\\midrule", *top, "\\bottomrule", "\\end{tabular}",
        "\\\\[6pt]",
        "\\begin{tabular}{llcccc}", "\\toprule",
        "Scen. & Method & Img.\\ @$T_0{+}1$ & Full (final) & Img.\\ (final) & Recovery \\\\", "\\midrule", *bot,
        "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
