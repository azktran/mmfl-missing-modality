"""Cố định seed để mọi lần chạy tái lập được."""

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Đặt seed cho random, numpy và torch (nếu có)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
