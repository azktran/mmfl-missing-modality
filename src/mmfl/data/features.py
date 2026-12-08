"""Nạp embedding CLIP đã tính sẵn, hoặc sinh embedding GIẢ để kiểm tra code.

Thư mục feats/ (sinh bởi scripts/extract_embeddings.py):
    {train,test}_img.npy, {train,test}_txt.npy  float16 [N, 512], đã chuẩn hoá L2
    {train,test}_y.npy                          int64 [N]
    classes.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class FeatureSet:
    img: torch.Tensor   # [N, D] float32
    txt: torch.Tensor   # [N, D] float32
    y: torch.Tensor     # [N] int64 (một nhãn) hoặc [N, C] float 0/1 (nhiều nhãn, vd MM-IMDb)
    num_classes: int
    synthetic: bool = False
    yp: torch.Tensor | None = None  # nhãn "chính" [N] int64: dùng để chia client, prototype, tính Gap

    def __post_init__(self):
        if self.yp is None:
            self.yp = self.y if self.y.dim() == 1 else self.y.argmax(1)

    @property
    def multilabel(self) -> bool:
        return self.y.dim() == 2

    def to(self, device):
        return FeatureSet(self.img.to(device), self.txt.to(device), self.y.to(device), self.num_classes,
                          self.synthetic, self.yp.to(device))

    def subset(self, idx):
        return FeatureSet(self.img[idx], self.txt[idx], self.y[idx], self.num_classes, self.synthetic, self.yp[idx])

    def __len__(self):
        return len(self.y)


def load_features(root: str | Path, split: str) -> FeatureSet:
    root = Path(root)
    img = torch.from_numpy(np.load(root / f"{split}_img.npy").astype(np.float32))
    txt = torch.from_numpy(np.load(root / f"{split}_txt.npy").astype(np.float32))
    yraw = np.load(root / f"{split}_y.npy")
    y = torch.from_numpy(yraw.astype(np.float32 if yraw.ndim == 2 else np.int64))
    yp = None
    if (root / f"{split}_yprimary.npy").exists():
        yp = torch.from_numpy(np.load(root / f"{split}_yprimary.npy").astype(np.int64))
    classes = json.loads((root / "classes.json").read_text(encoding="utf-8"))
    return FeatureSet(img, txt, y, len(classes), yp=yp)


def synthetic_features(train_y, test_y, num_classes, dim=512, img_signal=0.15, txt_signal=0.25, seed=0):
    """Embedding giả: mỗi lớp có một tâm riêng cho ảnh và cho chữ, cộng nhiễu, chuẩn hoá L2.

    Chữ được cho tín hiệu mạnh hơn ảnh (giống Food-101 thật, nơi tiêu đề công thức rất lộ tên món).
    Train và test dùng CHUNG tâm lớp. Chỉ để kiểm tra code — không phải kết quả.
    """
    g = torch.Generator().manual_seed(seed)
    ci = torch.randn(num_classes, dim, generator=g)
    ct = torch.randn(num_classes, dim, generator=g)

    def make(y, s):
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        gg = torch.Generator().manual_seed(seed + s)
        img = img_signal * ci[y] + torch.randn(len(y), dim, generator=gg)
        txt = txt_signal * ct[y] + torch.randn(len(y), dim, generator=gg)
        return FeatureSet(torch.nn.functional.normalize(img, dim=1), torch.nn.functional.normalize(txt, dim=1),
                          y, num_classes, synthetic=True)

    return make(train_y, 1), make(test_y, 2)


def load_labels(root: str | Path, split: str) -> np.ndarray:
    return np.load(Path(root) / f"{split}_y.npy")


def corrupt_text(fs: FeatureSet, frac: float, seed: int = 1234) -> FeatureSet:
    """Làm YẾU modality chữ: với tỉ lệ `frac` mẫu, thay embedding chữ bằng embedding chữ của một mẫu
    ngẫu nhiên KHÁC lớp chính. Giữ nguyên phân phối embedding, chỉ cắt bớt thông tin về nhãn.
    Seed cố định → cùng một bộ dữ liệu "chữ yếu" cho mọi seed chạy và mọi phương pháp."""
    if frac <= 0:
        return fs
    rng = np.random.default_rng(seed)
    yp = fs.yp.cpu().numpy()
    n = len(yp)
    pick = np.flatnonzero(rng.random(n) < frac)
    src = rng.integers(0, n, size=len(pick))
    bad = yp[src] == yp[pick]
    while bad.any():  # rút lại cho tới khi khác lớp
        src[bad] = rng.integers(0, n, size=int(bad.sum()))
        bad = yp[src] == yp[pick]
    txt = fs.txt.clone()
    txt[torch.from_numpy(pick)] = fs.txt[torch.from_numpy(src)]
    return FeatureSet(fs.img, txt, fs.y, fs.num_classes, fs.synthetic, fs.yp)
