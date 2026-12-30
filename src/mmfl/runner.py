"""Ghép mọi thứ cho một lần chạy: config → split → features → simulator → một dòng JSONL (I5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mmfl.data.features import corrupt_text, load_features, synthetic_features
from mmfl.data.splits import load_split, make_split, save_split, split_key
from mmfl.fl.simulator import run
from mmfl.utils.config import load_config
from mmfl.utils.seed import deterministic_requested, set_seed


def pick_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_data(feats: str | None, labels_dir: str = "data/upmc_meta", synthetic_kw: dict | None = None,
              subsample: float = 1.0):
    """feats=None → embedding GIẢ trên nhãn thật (chỉ để kiểm tra code).
    subsample < 1 → chỉ lấy một phần mẫu (chạy thử nhanh); split sẽ được sinh riêng cho cỡ dữ liệu đó."""
    if feats:
        return load_features(feats, "train"), load_features(feats, "test")
    ytr = np.load(Path(labels_dir) / "train_y.npy")
    yte = np.load(Path(labels_dir) / "test_y.npy")
    if subsample < 1:
        rng = np.random.default_rng(0)
        ytr = ytr[np.sort(rng.choice(len(ytr), int(subsample * len(ytr)), replace=False))]
        yte = yte[np.sort(rng.choice(len(yte), int(subsample * len(yte)), replace=False))]
    return synthetic_features(ytr, yte, int(max(ytr.max(), yte.max())) + 1, **(synthetic_kw or {}))


def get_split(cfg: dict, train_labels: np.ndarray, seed: int, splits_dir: str = "data/splits") -> dict:
    p = Path(splits_dir) / cfg["scenario"]["id"] / f"seed{seed}.json"
    if p.exists():
        s = load_split(p)
        if s["num_train"] == len(train_labels) and s.get("cfg_key") == split_key(cfg):
            return s
    s = make_split(cfg, train_labels, seed)
    save_split(s, p)
    return s


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def run_one(config_path, overrides, train, test, device="cpu", splits_dir="data/splits", verbose=False,
            on_final=None) -> dict:
    cfg = load_config(config_path, overrides)
    seed = int(cfg["seed"])
    set_seed(seed)
    split = get_split(cfg, train.yp.cpu().numpy(), seed, splits_dir)
    frac = float(cfg.get("data", {}).get("text_corrupt", 0) or 0)
    if frac > 0:  # thí nghiệm độ mạnh của chữ: làm yếu chữ ở cả train lẫn test (seed khác nhau cho hai tập)
        train, test = corrupt_text(train, frac, 1234), corrupt_text(test, frac, 4321)
    res = run(cfg, split, train, test, cfg["method"]["name"], device=device, verbose=verbose,
              on_final=on_final)
    res["config_hash"] = config_hash(cfg)
    res["text_corrupt"] = frac
    res["deterministic"] = deterministic_requested()
    res["overrides"] = overrides
    return res


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
