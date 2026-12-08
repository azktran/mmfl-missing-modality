"""Chạy MỘT thí nghiệm và ghi một dòng vào results/runs.jsonl.

  python scripts/run_experiment.py --config configs/exp/K2.yaml --feats feats --set method.name=adapter seed=1
  python scripts/run_experiment.py --config configs/exp/K2.yaml --synthetic --set fl.rounds=5   # thử code
"""

import argparse

import yaml

from mmfl.runner import append_jsonl, load_data, pick_device, run_one


def parse_sets(items):
    """['method.name=adapter', 'seed=1'] → {'method.name': 'adapter', 'seed': 1} (giá trị đọc như YAML)."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = yaml.safe_load(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp/K2.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè dạng khóa.con=giá_trị")
    ap.add_argument("--feats", default=None, help="thư mục embedding thật")
    ap.add_argument("--synthetic", action="store_true", help="embedding giả trên nhãn thật (chỉ thử code)")
    ap.add_argument("--labels", default="data/upmc_meta")
    ap.add_argument("--out", default="results/runs.jsonl")
    ap.add_argument("--device", default="auto")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if not a.feats and not a.synthetic:
        ap.error("cần --feats <thư mục> hoặc --synthetic")
    train, test = load_data(a.feats, a.labels)
    res = run_one(a.config, parse_sets(a.set), train, test, pick_device(a.device), verbose=a.verbose)
    append_jsonl(a.out, res)
    f = res["final"]
    print(f"{res['scenario']} {res['method']} seed{res['seed']}: full {f['full']['acc']:.2f} | "
          f"ảnh {f['image_only']['acc']:.2f} | chữ {f['text_only']['acc']:.2f} | gap {res['gap']} | {res['time_s']}s")


if __name__ == "__main__":
    main()
