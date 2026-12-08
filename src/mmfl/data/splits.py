"""Từ config + nhãn → file chia dữ liệu cố định cho từng seed (nhiệm vụ D4, D6).

Một file split chứa MỌI thứ cần để tái lập một lần chạy:
  - chỉ số validation (tách từ train TRƯỚC khi chia client),
  - chỉ số mẫu của từng client,
  - modality bị thiếu của từng client (D1, client-level),
  - round mà client bắt đầu có chữ (D6, kịch bản N; 0 = có từ đầu).
Mọi nhóm chạy cùng file này nên so sánh giữa các phương pháp là công bằng.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mmfl.data.partition import dirichlet_partition, iid_partition, missing_clients

SPLIT_VERSION = 1


def dirichlet_with_min_size(labels, num_clients, alpha, seed, min_size=10, max_tries=100):
    """Dirichlet nhưng bốc lại nếu có client quá ít mẫu (α nhỏ dễ sinh client rỗng)."""
    for t in range(max_tries):
        parts = dirichlet_partition(labels, num_clients, alpha, seed + 1000 * t)
        if min(len(p) for p in parts) >= min_size:
            return parts, t
    raise RuntimeError(f"Không chia được với alpha={alpha}: luôn có client < {min_size} mẫu")


def make_split(cfg: dict, train_labels: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(train_labels)
    k = cfg["fl"]["num_clients"]

    # 1) validation: phân tầng theo lớp, tách trước
    val_frac = cfg.get("eval", {}).get("val_fraction", 0.1)
    val_idx = []
    for c in np.unique(train_labels):
        idx_c = rng.permutation(np.where(train_labels == c)[0])
        val_idx.extend(idx_c[: int(round(val_frac * len(idx_c)))].tolist())
    val_idx = np.array(sorted(val_idx), dtype=int)
    pool = np.setdiff1d(np.arange(n), val_idx)

    # 2) chia client trên phần còn lại
    retries = 0
    if cfg["fl"]["partition"] == "iid":
        parts_local = iid_partition(len(pool), k, seed)
    elif cfg["fl"]["partition"] == "dirichlet":
        parts_local, retries = dirichlet_with_min_size(train_labels[pool], k, cfg["fl"]["alpha"], seed)
    else:
        raise ValueError(cfg["fl"]["partition"])
    parts = [pool[p] for p in parts_local]

    # 3) client thiếu modality (từ đầu tới cuối)
    miss = missing_clients(k, cfg["missing"]["client_rate"], cfg["missing"]["modality"], seed)

    # 4) lịch modality mới (D6): trước round T0 KHÔNG client nào có chữ,
    #    từ T0 một tỉ lệ q client nhận thêm chữ; số còn lại vẫn chỉ có ảnh tới hết.
    sch = cfg.get("schedule", {}) or {}
    t0 = int(sch.get("text_from_round", 0) or 0)
    text_from = {}
    if t0 > 0:
        q = float(sch.get("text_client_rate", 1.0))
        chosen = set(rng.choice(k, size=int(round(q * k)), replace=False).tolist())
        for c in range(k):
            text_from[c] = t0 if c in chosen else None  # None = không bao giờ có chữ
    else:
        for c in range(k):
            text_from[c] = None if "text" in miss.get(c, []) else 0

    clients = []
    for c in range(k):
        clients.append({
            "id": c,
            "indices": parts[c].tolist(),
            "missing": miss.get(c, []),
            "text_from_round": text_from[c],
        })
    return {
        "version": SPLIT_VERSION,
        "cfg_key": split_key(cfg),
        "scenario": cfg.get("scenario", {}).get("id", "default"),
        "seed": seed,
        "num_train": int(n),
        "val_indices": val_idx.tolist(),
        "dirichlet_retries": retries,
        "clients": clients,
    }


def split_key(cfg: dict) -> str:
    """Dấu vân tay của mọi tham số ảnh hưởng tới cách chia — để không dùng nhầm file split cũ."""
    import hashlib
    keys = {"fl": {k: cfg["fl"].get(k) for k in ("num_clients", "partition", "alpha")},
            "missing": cfg["missing"], "schedule": cfg.get("schedule"),
            "val": cfg.get("eval", {}).get("val_fraction", 0.1)}
    return hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:10]


def client_modalities(client: dict, rnd: int) -> tuple[bool, bool]:
    """(có ảnh, có chữ) của client ở round rnd — dùng trong vòng lặp FL."""
    has_img = "image" not in client["missing"]
    tf = client["text_from_round"]
    has_txt = "text" not in client["missing"] and tf is not None and rnd >= tf
    return has_img, has_txt


def split_stats(split: dict, train_labels: np.ndarray, num_classes: int) -> dict:
    """Thống kê để ghi vào bài: số mẫu, số lớp có mặt, độ lệch nhãn của mỗi client."""
    rows = []
    for c in split["clients"]:
        y = train_labels[np.asarray(c["indices"], dtype=int)]
        counts = np.bincount(y, minlength=num_classes)
        p = counts / max(1, counts.sum())
        nz = p[p > 0]
        rows.append({
            "id": c["id"], "n": int(len(y)), "classes_present": int((counts > 0).sum()),
            "entropy": float(-(nz * np.log(nz)).sum()),
            "missing": ",".join(c["missing"]) or "-",
            "text_from_round": c["text_from_round"],
        })
    ns = [r["n"] for r in rows]
    return {"clients": rows, "n_min": min(ns), "n_max": max(ns), "n_mean": float(np.mean(ns)),
            "max_entropy": float(np.log(num_classes))}


def save_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split), encoding="utf-8")


def load_split(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
