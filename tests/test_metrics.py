import math

import torch

from mmfl.eval.metrics import (
    bytes_to_threshold,
    classification_scores,
    comm_bytes_per_round,
    drop,
    evaluate,
    evaluate_all,
    fmt,
    gap,
    mean_std,
    retention,
    rounds_to_threshold,
)


def test_scores_perfect_and_macro():
    s = classification_scores([0, 1, 2, 2], [0, 1, 2, 2])
    assert s["acc"] == 100 and s["macro_f1"] == 100
    s = classification_scores([0, 0, 0, 1], [0, 0, 0, 0])
    assert s["acc"] == 75
    assert s["macro_f1"] < 50  # lớp 1 bị bỏ qua hoàn toàn → macro-F1 phạt nặng


def test_drop_ret_gap():
    assert drop(90, 81) == 9
    assert retention(90, 81) == 90
    assert math.isnan(retention(0, 5))
    assert gap({0: 80, 1: 70, 2: 90, 3: 60}, [1, 3]) == 20
    assert math.isnan(gap({0: 1}, []))


def test_rounds_to_threshold():
    h = [(1, 10), (2, 50), (3, 76), (4, 80)]
    assert rounds_to_threshold(h, 0.95) == 3  # 0.95 × 80 = 76
    assert rounds_to_threshold(h, 0.95, ref=100) is None
    assert bytes_to_threshold(h, 1000, 0.95) == 3000
    assert comm_bytes_per_round(100, 10) == 8000


def test_mean_std_fmt():
    m, s = mean_std([1, 2, 3])
    assert m == 2 and abs(s - 1) < 1e-9
    assert fmt([84.0, 85.0, 86.0]) == "85.0 ± 1.0"
    assert fmt([]) == "–"


class OnlyText(torch.nn.Module):
    """Model đồ chơi: đoán lớp = dấu của chữ; nếu không có chữ thì luôn đoán lớp 0."""
    def forward(self, img, txt, mask):
        s = txt[:, 0]
        return torch.stack([-s, s], 1)


def test_evaluate_scenarios_override_mask():
    torch.manual_seed(0)
    y = torch.tensor([0, 1] * 20)
    txt = torch.zeros(40, 512)
    txt[:, 0] = torch.where(y == 1, 1.0, -1.0)
    img = torch.randn(40, 512)
    loader = [(img[i:i + 8], txt[i:i + 8], y[i:i + 8]) for i in range(0, 40, 8)]
    res = evaluate_all(OnlyText(), loader)
    assert res["full"]["acc"] == 100
    assert res["text_only"]["acc"] == 100   # ẩn ảnh: model không cần ảnh
    assert res["image_only"]["acc"] == 50   # chữ bị xoá về 0 → luôn đoán lớp 0
    assert evaluate(OnlyText(), loader, "image_only")["macro_f1"] < 50
