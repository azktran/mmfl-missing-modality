"""Chia dữ liệu cho các client và tạo mặt nạ thiếu modality (nhiệm vụ D4)."""

import numpy as np


def iid_partition(num_samples: int, num_clients: int, seed: int) -> list[np.ndarray]:
    """Chia đều ngẫu nhiên chỉ số mẫu cho các client."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(num_samples)
    return [part for part in np.array_split(idx, num_clients)]


def dirichlet_partition(
    labels: np.ndarray, num_clients: int, alpha: float, seed: int
) -> list[np.ndarray]:
    """Chia non-IID theo phân phối Dirichlet: alpha càng nhỏ, mỗi client càng lệch về vài lớp."""
    rng = np.random.default_rng(seed)
    client_idx: list[list[int]] = [[] for _ in range(num_clients)]
    for c in np.unique(labels):
        idx_c = rng.permutation(np.where(labels == c)[0])
        props = rng.dirichlet(alpha * np.ones(num_clients))
        cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx_c, cuts)):
            client_idx[k].extend(part.tolist())
    return [np.array(sorted(ix), dtype=int) for ix in client_idx]


def missing_clients(
    num_clients: int, client_rate: float, modality: str, seed: int
) -> dict[int, list[str]]:
    """Chọn client bị thiếu modality.

    Trả về {client_id: [modality bị thiếu]}. modality = "text", "image" hoặc "mixed"
    (mixed: nửa số client thiếu chữ, nửa thiếu ảnh).
    """
    if modality not in {"text", "image", "mixed"}:
        raise ValueError(f"modality không hợp lệ: {modality}")
    rng = np.random.default_rng(seed)
    n_missing = int(round(client_rate * num_clients))
    chosen = rng.choice(num_clients, size=n_missing, replace=False)
    out: dict[int, list[str]] = {}
    for i, k in enumerate(sorted(chosen.tolist())):
        if modality == "mixed":
            out[k] = ["text"] if i % 2 == 0 else ["image"]
        else:
            out[k] = [modality]
    return out
