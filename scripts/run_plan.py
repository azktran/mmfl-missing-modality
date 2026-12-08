"""Chạy cả kế hoạch results/run_plan.csv (I6, I7, I10, I11). Bỏ qua lần chạy đã có trong file kết quả,
nên tắt giữa chừng rồi chạy lại là chạy tiếp.

  python scripts/run_plan.py --feats feats --priority P0 P1 P2
  python scripts/run_plan.py --synthetic --set fl.rounds=8 schedule.text_from_round=4 --out results/synthetic/runs.jsonl
"""

import argparse
import csv
import time

from mmfl.runner import append_jsonl, load_data, pick_device, read_jsonl, run_one
from run_experiment import parse_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="results/run_plan.csv")
    ap.add_argument("--priority", nargs="*", default=["P0", "P1", "P2"])
    ap.add_argument("--feats", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--labels", default="data/upmc_meta")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè chung cho MỌI lần chạy")
    ap.add_argument("--n_t0", type=int, default=None, help="ghi đè round T0 CHỈ cho kịch bản N (chạy thử ngắn)")
    ap.add_argument("--out", default="results/runs.jsonl")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if not a.feats and not a.synthetic:
        ap.error("cần --feats <thư mục> hoặc --synthetic")

    rows = [r for r in csv.DictReader(open(a.plan, encoding="utf-8")) if r["priority"] in a.priority]
    done = {(r["scenario"], r["method"], r["seed"]) for r in read_jsonl(a.out)}
    todo = [r for r in rows if (r["scenario"], r["method"], int(r["seed"])) not in done]
    print(f"{len(rows)} lần chạy trong kế hoạch, {len(rows) - len(todo)} đã xong, còn {len(todo)}")
    train, test = load_data(a.feats, a.labels)
    device = pick_device(a.device)
    common = parse_sets(a.set)
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        ov = {**common, "method.name": r["method"], "seed": int(r["seed"])}
        if a.n_t0 is not None and r["scenario"].startswith("N"):
            ov["schedule.text_from_round"] = a.n_t0
        res = run_one(f"configs/exp/{r['scenario']}.yaml", ov, train, test, device)
        res["priority"] = r["priority"]
        append_jsonl(a.out, res)
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] {r['scenario']} {r['method']} s{r['seed']}: full {res['final']['full']['acc']:.1f} "
              f"ảnh {res['final']['image_only']['acc']:.1f} | {res['time_s']}s | còn ≈{el / i * (len(todo) - i) / 60:.0f} phút",
              flush=True)


if __name__ == "__main__":
    main()
