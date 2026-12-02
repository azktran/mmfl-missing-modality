"""Các hàm gộp trọng số phía server."""

import numpy as np


def fedavg(weights: list[list[np.ndarray]], num_samples: list[int]) -> list[np.ndarray]:
    """FedAvg (McMahan et al., 2017): trung bình có trọng số theo số mẫu của mỗi client."""
    if len(weights) != len(num_samples) or not weights:
        raise ValueError("weights và num_samples phải cùng độ dài và khác rỗng")
    total = float(sum(num_samples))
    return [
        sum(w[layer] * (n / total) for w, n in zip(weights, num_samples, strict=True))
        for layer in range(len(weights[0]))
    ]
