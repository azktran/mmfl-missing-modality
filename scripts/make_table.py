"""Gom kết quả nhiều seed thành bảng LaTeX (nhiệm vụ D3).

Đầu vào: file JSONL, mỗi dòng một lần chạy:
  {"scenario": "K2", "method": "fedavg", "seed": 0,
   "final": {"full": {"acc": ..}, "image_only": {"acc": ..}, "text_only": {"acc": ..}}}

Ví dụ:
  python scripts/make_table.py results/runs.jsonl --scenario K2 --metric acc
"""

import argparse
import collections
import json
from pathlib import Path

from mmfl.eval.metrics import drop, fmt, retention

TEMPLATE = Path(__file__).resolve().parents[1] / "results" / "main_table_template.tex"
ORDER = ["centralized", "local", "uni_image", "uni_text", "fedavg", "fedprox", "pmcmfl", "adapter", "meta_adapter"]


def build_rows(runs, scenario, metric):
    by_method = collections.defaultdict(list)
    for r in runs:
        if r["scenario"] == scenario:
            by_method[r["method"]].append(r["final"])
    rows = []
    for m in sorted(by_method, key=lambda x: ORDER.index(x) if x in ORDER else 99):
        fs = by_method[m]
        full = [f["full"][metric] for f in fs]
        img = [f["image_only"][metric] for f in fs]
        txt = [f["text_only"][metric] for f in fs]
        d = [drop(a, b) for a, b in zip(full, img)]
        ret = [retention(a, b) for a, b in zip(full, img)]
        cells = [fmt(full), fmt(img), fmt(txt), fmt(d), fmt(ret)]
        rows.append(f"{m.replace('_', '-')} & " + " & ".join(c.replace("±", r"$\pm$") for c in cells) + r" \\")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--scenario", default="K2")
    ap.add_argument("--metric", default="acc", choices=["acc", "macro_f1"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = [json.loads(line) for line in open(a.runs, encoding="utf-8") if line.strip()]
    tex = TEMPLATE.read_text(encoding="utf-8").replace("%% ROWS", "\n".join(build_rows(runs, a.scenario, a.metric)))
    if a.out:
        Path(a.out).write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
