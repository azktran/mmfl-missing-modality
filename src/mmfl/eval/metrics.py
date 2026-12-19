"""Thước đo cho mọi RQ (nhiệm vụ D3).

Quy ước giao diện model dùng chung cả dự án:
    logits = model(img, txt, mask)
    img, txt: tensor [B, 512] (embedding CLIP đã tính sẵn)
    mask:     tensor [B, 2] kiểu float, cột 0 = có ảnh, cột 1 = có chữ (1 có, 0 thiếu)

Kịch bản test (luôn chấm trên CÙNG một tập test):
    full        có cả ảnh và chữ
    image_only  ẩn chữ
    text_only   ẩn ảnh
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SCENARIOS = {
    "full": (1.0, 1.0),
    "image_only": (1.0, 0.0),
    "text_only": (0.0, 1.0),
}


def classification_scores(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Accuracy và macro-F1, tính bằng %."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "acc": 100.0 * accuracy_score(y_true, y_pred),
        "macro_f1": 100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def evaluate(model, loader: Iterable, scenario: str = "full", device: str = "cpu") -> dict[str, float]:
    """Chấm model trên loader theo một kịch bản test.

    loader trả về (img, txt, y) hoặc (img, txt, mask, y); mask của dữ liệu bị GHI ĐÈ theo scenario,
    để cùng một tập test cho ra ba con số full / image_only / text_only.
    """
    import torch

    if scenario not in SCENARIOS:
        raise ValueError(f"scenario không hợp lệ: {scenario}")
    has_img, has_txt = SCENARIOS[scenario]
    was_training = model.training
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for batch in loader:
            img, txt, y = batch[0], batch[1], batch[-1]
            img, txt = img.to(device), txt.to(device)
            mask = torch.tensor([has_img, has_txt], dtype=img.dtype, device=device).expand(len(y), 2)
            logits = model(img * mask[:, :1], txt * mask[:, 1:], mask)
            preds.append(logits.argmax(1).cpu())
            ys.append(torch.as_tensor(y).cpu())
    if was_training:
        model.train()
    return classification_scores(torch.cat(ys).numpy(), torch.cat(preds).numpy())


def evaluate_all(model, loader, device: str = "cpu") -> dict[str, dict[str, float]]:
    """Ba kịch bản test một lượt: {'full': {...}, 'image_only': {...}, 'text_only': {...}}."""
    return {s: evaluate(model, loader, s, device) for s in SCENARIOS}


# ---------- RQ1: độ bền khi thiếu ----------

def drop(full: float, missing: float) -> float:
    """Drop = điểm khi đủ − điểm khi thiếu (điểm %, càng nhỏ càng tốt)."""
    return full - missing


def retention(full: float, missing: float) -> float:
    """Ret = điểm khi thiếu / điểm khi đủ × 100 (%, càng gần 100 càng tốt)."""
    if full <= 0:
        return float("nan")
    return 100.0 * missing / full


# ---------- RQ5: công bằng giữa client ----------

def gap(per_client: dict[int, float], missing_ids: Iterable[int]) -> float:
    """Gap = trung bình điểm của client đủ modality − trung bình của client bị thiếu.

    per_client: {client_id: điểm trên tập test cục bộ của client đó}.
    """
    missing_ids = set(missing_ids)
    full_vals = [v for k, v in per_client.items() if k not in missing_ids]
    miss_vals = [v for k, v in per_client.items() if k in missing_ids]
    if not full_vals or not miss_vals:
        return float("nan")
    return float(np.mean(full_vals) - np.mean(miss_vals))


# ---------- RQ2 / RQ6: tốc độ hội tụ ----------

def rounds_to_threshold(history: Sequence[tuple[int, float]], frac: float = 0.95, ref: float | None = None):
    """Round đầu tiên đạt frac × ref (ref mặc định = điểm ở round cuối).

    history: [(round, điểm)] theo thứ tự round. Trả về None nếu không bao giờ đạt.
    """
    if not history:
        return None
    target = frac * (history[-1][1] if ref is None else ref)
    for r, v in history:
        if v >= target:
            return r
    return None


def bytes_to_threshold(history, bytes_per_round: float, frac: float = 0.95, ref: float | None = None):
    """Tổng byte truyền (lên + xuống) tới khi đạt ngưỡng; None nếu không đạt."""
    r = rounds_to_threshold(history, frac, ref)
    return None if r is None else r * bytes_per_round


def comm_bytes_per_round(params_sent: int, clients_per_round: int, bytes_per_param: int = 4) -> int:
    """Byte mỗi round = số tham số gửi × 4 byte × 2 chiều × số client tham gia."""
    return params_sent * bytes_per_param * 2 * clients_per_round


# ---------- Tổng hợp qua seed ----------

def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Trung bình và độ lệch chuẩn MẪU (ddof=1); 1 seed thì std = 0."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def fmt(values: Sequence[float], digits: int = 1) -> str:
    """'84.3 ± 0.6' để dán thẳng vào bảng."""
    m, s = mean_std(values)
    if math.isnan(m):
        return "–"
    return f"{m:.{digits}f} ± {s:.{digits}f}"
