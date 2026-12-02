"""Điểm vào chạy một thí nghiệm.

Ví dụ:
    python scripts/run_experiment.py --config configs/default.yaml
"""

import argparse

from mmfl.utils.config import load_config
from mmfl.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    # TODO(I1, I3, I4): dựng client theo cfg, chạy mô phỏng Flower, ghi log.
    print(f"Loaded config: method={cfg['method']['name']}, clients={cfg['fl']['num_clients']}")


if __name__ == "__main__":
    main()
