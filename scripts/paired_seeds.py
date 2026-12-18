"""Hiệu số theo từng seed (cùng seed = cùng cách chia dữ liệu) cho các so sánh chính.
python scripts/paired_seeds.py  → in bảng và ghi paper/tables/paired_seeds.tex"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return [json.loads(l) for l in open(ROOT / p, encoding="utf-8") if l.strip()]


def get(runs, sc, m, seed, key, extra=None):
    out = [x for x in runs if x["scenario"] == sc and x["method"] == m and x["seed"] == seed and x["eval_on"] == "test"
           and (extra is None or extra(x))]
    assert len(out) == 1, (sc, m, seed, len(out))
    return out[0]["final"][key]["acc"]


food, imdb = load("results/runs.jsonl"), load("results/mmimdb/runs.jsonl")
ts = load("results/text_strength/runs.jsonl")
s0 = lambda x: (x.get("text_corrupt") or 0) == 0
ROWS = [  # (nhãn, runs, kịch bản, A, B, chỉ số, bộ lọc)
    ("Food-101", "N3", "AD-extend $-$ Naive", "Image only", food, "ad_extend", "naive", "image_only", None),
    ("Food-101", "N3", "AD-extend $-$ Naive", "Full", food, "ad_extend", "naive", "full", None),
    ("Food-101", "N1", "AD-extend $-$ Naive", "Image only", food, "ad_extend", "naive", "image_only", None),
    ("Food-101", "N1", "AD-extend $-$ Naive", "Full", food, "ad_extend", "naive", "full", None),
    ("Food-101", "K0", "AD $-$ FedAvg-0", "Image only", food, "adapter", "fedavg", "image_only", None),
    ("Food-101", "K2", "AD $-$ FedAvg-0", "Image only", food, "adapter", "fedavg", "image_only", None),
    ("Food-101", "K2", "AD $-$ FedAvg-0", "Full", food, "adapter", "fedavg", "full", None),
    ("MM-IMDb", "N3", "AD-extend $-$ Naive", "Image only", imdb, "ad_extend", "naive", "image_only", None),
    ("MM-IMDb", "N1", "AD-extend $-$ Naive", "Full", imdb, "ad_extend", "naive", "full", None),
]
lines, tex = [], []
for ds, sc, comp, metric, runs, a, b, key, f in ROWS:
    d = [get(runs, sc, a, s, key, f) - get(runs, sc, b, s, key, f) for s in (0, 1, 2)]
    sign = "all $+$" if all(v > 0 for v in d) else ("all $-$" if all(v < 0 for v in d) else "mixed")
    lines.append(f"{ds:9} {sc} {comp.replace('$-$','-'):22} {metric:10} " + " ".join(f"{v:+6.2f}" for v in d)
                 + f"  TB {sum(d)/3:+.2f}  {sign.replace('$','')}")
    tex.append(f"{ds} & {sc} & {comp} & {metric} & " + " & ".join(f"{v:+.1f}" for v in d) + f" & {sum(d)/3:+.1f} & {sign} \\\\")
print("\n".join(lines))
(ROOT / "paper/tables/paired_seeds.tex").write_text(r"""\begin{table}[h]
\centering
\small
\caption{Per-seed differences for the main comparisons (points; accuracy on Food-101, micro-F1 on MM-IMDb). Both
methods in a pair use the same seed and therefore the same client partition and test set.}
\label{tab:paired}
\begin{tabular}{llllrrrrl}
\toprule
Data & Scen. & Comparison & Metric & Seed 0 & Seed 1 & Seed 2 & Mean & Sign \\
\midrule
""" + "\n".join(tex) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")
