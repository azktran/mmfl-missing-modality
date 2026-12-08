from pathlib import Path

from mmfl.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_scenario_inherits_default():
    cfg = load_config(ROOT / "configs/exp/K6.yaml")
    assert cfg["fl"]["alpha"] == 0.1
    assert cfg["fl"]["num_clients"] == 10  # lấy từ default
    assert cfg["missing"] == {"client_rate": 0.5, "modality": "text"}


def test_all_scenarios_load():
    for p in sorted((ROOT / "configs/exp").glob("*.yaml")):
        cfg = load_config(p)
        assert cfg["scenario"]["id"] == p.stem
        assert 0.0 <= cfg["missing"]["client_rate"] <= 1.0


def test_overrides():
    cfg = load_config(ROOT / "configs/exp/K2.yaml", {"train.lr": 0.01})
    assert cfg["train"]["lr"] == 0.01
