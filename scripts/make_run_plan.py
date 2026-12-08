"""D5: kế hoạch chạy (kịch bản × phương pháp × seed) kèm ưu tiên và ước tính thời gian.

  python scripts/make_run_plan.py --bench results/benchmark_cpu.json --out results/run_plan.csv

Ưu tiên: P0 = phải xong trước M3 (bảng chính); P1 = cần cho bài nộp; P2 = làm nếu còn thời gian.
Thời gian là ƯỚC TÍNH từ benchmark một round trên dữ liệu giả (scripts/benchmark_round.py),
nhân hệ số chi phí của từng phương pháp (hệ số là giả định, ghi rõ trong COST).
"""

import argparse
import csv
import json
from pathlib import Path

SEEDS = [0, 1, 2]
# Hệ số so với một round FedAvg. 1.0 = đo được; các số khác là giả định, cập nhật khi có code thật.
COST = {
    "centralized": 1.0, "local": 1.0, "uni_image": 0.8, "uni_text": 0.8, "fedavg": 1.0, "fedprox": 1.1,
    "adapter": 1.0, "adapter_nodrop": 1.0, "adapter_noadapter": 0.9, "adapter_p0.1": 1.0, "adapter_p0.5": 1.0,
    "pmcmfl": 1.3, "meta_adapter": 2.0, "retrain": 1.0, "naive": 1.0, "ad_extend": 1.0,
}

PLAN = [
    # (ưu tiên, RQ, kịch bản, phương pháp, seeds)
    *[("P0", "RQ1", "K2", m, SEEDS) for m in
      ["centralized", "local", "uni_image", "uni_text", "fedavg", "fedprox", "adapter"]],
    # chỉnh trên VALIDATION (eval.on=val), 1 seed: p của dropout và lr — chốt trước khi chạy bảng chính
    *[("P0", "tune", "K2", m, [0], "eval.on=val") for m in ["adapter_p0.1", "adapter", "adapter_p0.5", "fedavg"]],
    *[("P0", "tune", "K2", m, [0], f"eval.on=val train.lr={lr}") for m in ["fedavg", "adapter"]
      for lr in ["0.0003", "0.003"]],
    *[("P1", "RQ1/RQ5", k, m, SEEDS) for k in ["K0", "K1", "K3"] for m in ["fedavg", "adapter"]],
    *[("P1", "RQ3", "K2", m, SEEDS) for m in ["adapter_nodrop", "adapter_noadapter"]],
    *[("P1", "RQ6", "N1", m, SEEDS) for m in ["retrain", "naive", "ad_extend"]],
    ("P1", "RQ7", "K2", "meta_adapter", SEEDS), ("P1", "RQ7", "N1", "meta_adapter", SEEDS),
    *[("P2", "RQ4", k, m, SEEDS) for k in ["K4", "K5", "K6", "K7", "K8"] for m in ["fedavg", "adapter"]],
    *[("P2", "RQ6", k, m, SEEDS) for k in ["N2", "N3"] for m in ["retrain", "naive", "ad_extend"]],
    *[("P2", "baseline", k, "pmcmfl", SEEDS) for k in ["K2", "K5"]],
]


# MM-IMDb (bộ dữ liệu thứ hai, nhiều nhãn): chỉ các dòng kiểm chứng hai kết luận chính.
PLAN_MMIMDB = [
    *[("P0", "tune", "K2", m, [0], "eval.on=val") for m in ["adapter_p0.1", "adapter", "adapter_p0.5", "fedavg"]],
    *[("P0", "tune", "K2", m, [0], f"eval.on=val train.lr={lr}") for m in ["fedavg", "adapter"]
      for lr in ["0.0003", "0.003"]],
    *[("P0", "RQ1/RQ3", "K2", m, SEEDS) for m in ["fedavg", "adapter", "adapter_nodrop", "adapter_noadapter"]],
    *[("P0", "RQ1", "K0", m, SEEDS) for m in ["fedavg", "adapter"]],
    *[("P0", "RQ6", k, m, SEEDS) for k in ["N1", "N3"] for m in ["retrain", "naive", "ad_extend"]],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="results/benchmark_cpu.json")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--out", default="results/run_plan.csv")
    ap.add_argument("--mmimdb", action="store_true", help="kế hoạch rút gọn cho MM-IMDb")
    a = ap.parse_args()
    sec_round = json.loads(Path(a.bench).read_text(encoding="utf-8"))["sec_per_round_median"]

    rows, totals = [], {}
    for item in (PLAN_MMIMDB if a.mmimdb else PLAN):
        pr, rq, sc, m, seeds = item[:5]
        extra = item[5] if len(item) > 5 else ""
        for s in seeds:
            minutes = a.rounds * sec_round * COST[m] / 60
            rows.append({"priority": pr, "rq": rq, "scenario": sc, "method": m, "seed": s,
                         "est_cpu_minutes": round(minutes, 1),
                         "overrides": extra,
                         "cmd": f"python scripts/run_experiment.py --feats feats --config configs/exp/{sc}.yaml "
                                f"--set method.name={m} seed={s} {extra}".strip().replace("--feats feats", "--feats feats_mmimdb" if a.mmimdb else "--feats feats"),
                         "status": "todo"})
            totals.setdefault(pr, [0, 0.0])
            totals[pr][0] += 1
            totals[pr][1] += minutes
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cum = 0.0
    for pr in sorted(totals):
        n, mins = totals[pr]
        cum += mins
        print(f"{pr}: {n:3d} lần chạy, ≈ {mins / 60:.1f} giờ CPU (cộng dồn {cum / 60:.1f} giờ)")
    print(f"Tổng: {len(rows)} lần chạy → {a.out}")


if __name__ == "__main__":
    main()
