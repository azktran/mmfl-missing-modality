"""Sinh file split cho mọi kịch bản × seed (nhiệm vụ D4).

Cần file nhãn train dạng .npy (sinh ra bởi extract_embeddings.py: <feats>/train_y.npy).
Chưa có dữ liệu thật thì dùng --synthetic để thử với nhãn giả cùng kích thước UPMC Food-101.

  python scripts/prepare_data.py --labels feats/train_y.npy --scenarios configs/exp/*.yaml
  python scripts/prepare_data.py --synthetic --scenarios configs/exp/K*.yaml configs/exp/N*.yaml
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from mmfl.data.splits import make_split, save_split, split_stats
from mmfl.utils.config import load_config

# Kích thước gần đúng của UPMC Food-101 (train); kiểm tra lại khi có dữ liệu thật.
SYNTH_TRAIN, SYNTH_CLASSES = 67_988, 101


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="train_y.npy")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--stats", default="results/split_stats.csv")
    a = ap.parse_args()

    if a.synthetic:
        rng = np.random.default_rng(0)
        labels = rng.integers(0, SYNTH_CLASSES, SYNTH_TRAIN)
        num_classes = SYNTH_CLASSES
    else:
        labels = np.load(a.labels)
        prim = Path(a.labels).with_name(Path(a.labels).name.replace("_y.npy", "_yprimary.npy"))
        if labels.ndim == 2:  # nhiều nhãn (MM-IMDb): chia client theo nhãn chính
            num_classes = labels.shape[1]
            labels = np.load(prim) if prim.exists() else labels.argmax(1)
        else:
            num_classes = int(labels.max()) + 1

    Path(a.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(a.stats, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "seed", "n_min", "n_mean", "n_max", "classes_min", "entropy_mean",
                    "max_entropy", "n_missing_clients", "dirichlet_retries"])
        for sc in a.scenarios:
            cfg = load_config(sc)
            sid = cfg["scenario"]["id"]
            for seed in cfg["eval"]["seeds"]:
                split = make_split(cfg, labels, seed)
                save_split(split, Path(a.out) / sid / f"seed{seed}.json")
                st = split_stats(split, labels, num_classes)
                w.writerow([sid, seed, st["n_min"], round(st["n_mean"]), st["n_max"],
                            min(r["classes_present"] for r in st["clients"]),
                            round(float(np.mean([r["entropy"] for r in st["clients"]])), 2),
                            round(st["max_entropy"], 2),
                            sum(1 for c in split["clients"] if c["missing"]), split["dirichlet_retries"]])
            print(f"{sid}: {len(cfg['eval']['seeds'])} seed → {Path(a.out) / sid}")
    print(f"Thống kê: {a.stats}")


if __name__ == "__main__":
    main()
