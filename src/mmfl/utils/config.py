"""Đọc file YAML cấu hình thí nghiệm."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Trả về cấu hình dạng dict từ file YAML."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
