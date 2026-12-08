"""Chọn siêu tham số từ các lần chạy "tune" (chấm trên VALIDATION, không đụng tập test).

- lr: giá trị cho điểm Full trung bình của FedAvg-0 và AD cao nhất (dùng CHUNG cho mọi phương pháp, để công bằng).
- p (modality dropout): giá trị cho trung bình (Full + Ảnh-only) của AD cao nhất, chạy ở lr mặc định.
In ra chuỗi để dán vào `run_plan.py --set ...`.

  python scripts/choose_hparams.py results/runs.jsonl
"""

import argparse
import collections
import json

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--default_lr", type=float, default=None)
    a = ap.parse_args()
    runs = [json.loads(x) for x in open(a.runs, encoding="utf-8") if x.strip()]
    tune = [r for r in runs if r.get("eval_on") == "val"]
    default_lr = a.default_lr or yaml.safe_load(open("configs/default.yaml"))["train"]["lr"]

    by_lr = collections.defaultdict(list)
    by_p = {}
    for r in tune:
        ov = dict(x.split("=", 1) for x in (r.get("plan_overrides") or "").split() if "=" in x)
        lr = float(ov.get("train.lr", default_lr))
        if r["method"] in ("fedavg", "adapter"):
            by_lr[lr].append(r["final"]["full"]["acc"])
        if r["method"].startswith("adapter") and "train.lr" not in ov:
            p = {"adapter_p0.1": 0.1, "adapter": 0.3, "adapter_p0.5": 0.5}.get(r["method"])
            if p is not None:
                by_p[p] = (r["final"]["full"]["acc"] + r["final"]["image_only"]["acc"]) / 2
    complete = {lr: sum(v) / len(v) for lr, v in by_lr.items() if len(v) == 2}
    if not complete or not by_p:
        raise SystemExit("Chưa đủ lần chạy tune: chạy run_plan.py --rq tune trước")
    lr = max(complete, key=complete.get)
    p = max(by_p, key=by_p.get)
    for k, v in sorted(complete.items()):
        print(f"  lr={k:g}: Full TB (FedAvg-0, AD) = {v:.1f}")
    for k, v in sorted(by_p.items()):
        print(f"  p={k}: (Full + Ảnh-only)/2 của AD = {v:.1f}")
    print(f"CHỌN: train.lr={lr:g} method.p_drop={p}")


if __name__ == "__main__":
    main()
