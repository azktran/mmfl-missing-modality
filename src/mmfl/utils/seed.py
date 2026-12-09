"""Cố định seed để mọi lần chạy tái lập được.

Chế độ tất định (bật bằng biến môi trường MMFL_DETERMINISTIC=1, hoặc set_seed(..., deterministic=True)):
PyTorch chỉ dùng thuật toán cho kết quả y hệt giữa các lần chạy trên CÙNG loại phần cứng.
Mặc định TẮT để giữ nguyên các kết quả đã công bố (chúng được chạy khi chế độ này tắt; trên cùng GPU T4
chạy lại vẫn ra trùng). Bật lên có thể làm số lệch vài phần trăm điểm so với bản công bố và chạy chậm hơn chút.
Giữa hai loại GPU khác nhau thì không chế độ nào bảo đảm trùng từng chữ số.
"""

import os
import random

import numpy as np


def deterministic_requested() -> bool:
    return os.environ.get("MMFL_DETERMINISTIC", "0") not in ("", "0", "false", "False")


def set_seed(seed: int, deterministic: bool | None = None) -> None:
    """Đặt seed cho random, numpy và torch (nếu có); tuỳ chọn bật chế độ tất định."""
    random.seed(seed)
    np.random.seed(seed)
    if deterministic is None:
        deterministic = deterministic_requested()
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS cần để tất định
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
