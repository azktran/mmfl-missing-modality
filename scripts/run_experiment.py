"""Điểm vào chạy một thí nghiệm.

Ví dụ:
    python scripts/run_experiment.py --config configs/exp/K2.yaml --set method.name=adapter seed=1
"""

import argparse

import yaml

from mmfl.utils.config import load_config
from mmfl.utils.seed import set_seed


def parse_sets(items):
    """['method.name=adapter', 'seed=1'] → {'method.name': 'adapter', 'seed': 1} (giá trị đọc như YAML)."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = yaml.safe_load(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="ghi đè dạng khóa.con=giá_trị")
    args = parser.parse_args()
    cfg = load_config(args.config, parse_sets(args.set))
    set_seed(cfg["seed"])
    # TODO(I1, I3, I4): dựng client theo cfg + data/splits/<kịch bản>/seed<k>.json, chạy FL, ghi JSONL cho make_table.py.
    print(f"Loaded config: scenario={cfg.get('scenario', {}).get('id', '-')}, "
          f"method={cfg['method']['name']}, seed={cfg['seed']}, clients={cfg['fl']['num_clients']}")


if __name__ == "__main__":
    main()
