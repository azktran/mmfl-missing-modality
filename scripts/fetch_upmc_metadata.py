"""Tải metadata UPMC Food-101 (danh sách train/val/test, chữ của từng mẫu, chỉ số lớp) từ GitHub
và ghi nhãn ra .npy. Không cần ảnh — đủ để sinh file chia client thật (prepare_data.py).

Nguồn: YiLunLee/missing_aware_prompts (CVPR 2023), cũng là giao thức mà Fed-PRIME (ICCV 2025) dùng.
Quy ước: gộp val vào train (như repo gốc), bỏ mẫu không có chữ.

  python scripts/fetch_upmc_metadata.py --out data/upmc_meta
Kết quả (08/12/2026): 67.972 train, 22.716 test, 101 lớp, 591–713 mẫu train mỗi lớp.
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://raw.githubusercontent.com/YiLunLee/missing_aware_prompts/refs/heads/main/datasets/Food101/"


def class_of(name: str) -> str:
    return name[: name.rindex("_")]


def build(meta_dir: Path):
    cls_idx = json.loads((meta_dir / "class_idx.json").read_text())
    text = json.loads((meta_dir / "text.json").read_text())
    split = json.loads((meta_dir / "split.json").read_text())
    rows = {
        "train": [s for s in split["train"] + split.get("val", []) if s in text],
        "test": [s for s in split["test"] if s in text],
    }
    classes = sorted(cls_idx, key=lambda c: cls_idx[c])
    return rows, classes, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/upmc_meta")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("class_idx.json", "split.json", "text.json"):
        if not (out / f).exists():
            urllib.request.urlretrieve(BASE + f, out / f)
    rows, classes, _ = build(out)
    cmap = {c: i for i, c in enumerate(classes)}
    for sp, names in rows.items():
        np.save(out / f"{sp}_y.npy", np.array([cmap[class_of(n)] for n in names], dtype=np.int64))
        (out / f"{sp}_names.json").write_text(json.dumps(names))
    (out / "classes.json").write_text(json.dumps(classes))
    y = np.load(out / "train_y.npy")
    cnt = np.bincount(y)
    print(f"train {len(rows['train'])}, test {len(rows['test'])}, {len(classes)} lớp, "
          f"mỗi lớp {cnt.min()}–{cnt.max()} mẫu train → {out}")


if __name__ == "__main__":
    main()
