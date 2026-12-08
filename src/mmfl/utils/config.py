"""Đọc file YAML cấu hình thí nghiệm.

Một file config có thể khai báo `base: <đường dẫn>` để kế thừa file khác; chỉ cần ghi
các khóa khác với file gốc. Khóa lồng nhau được gộp sâu (deep merge).
"""

from copy import deepcopy
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Gộp `override` vào bản sao của `base`, gộp sâu với dict lồng nhau."""
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def set_by_path(cfg: dict, dotted: str, value) -> None:
    """Ghi đè một khóa dạng 'fl.alpha' (dùng cho tham số dòng lệnh --set)."""
    node = cfg
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Trả về cấu hình dạng dict, đã gộp với file `base` (nếu có) và các ghi đè."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    for k, v in (overrides or {}).items():
        set_by_path(cfg, k, v)
    return cfg
