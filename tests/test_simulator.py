import numpy as np
import pytest
import torch

from mmfl.data.features import synthetic_features
from mmfl.data.splits import make_split
from mmfl.fl.simulator import aggregate, run, upload_params
from mmfl.methods.registry import METHODS, get_method
from mmfl.models.reference import AdapterFusion
from mmfl.utils.config import load_config

RNG = np.random.default_rng(0)
YTR, YTE = RNG.integers(0, 10, 800), RNG.integers(0, 10, 200)
TR, TE = synthetic_features(YTR, YTE, 10, img_signal=0.4, txt_signal=0.6)


def cfg_for(scen, **ov):
    return load_config(f"configs/exp/{scen}.yaml", {"fl.rounds": 2, "fl.num_clients": 4, **ov})


@pytest.mark.parametrize("method", sorted(METHODS))
def test_every_method_runs_and_reports(method):
    cfg = cfg_for("N1" if method in {"retrain", "naive", "ad_extend"} else "K2", **{"schedule.text_from_round": 2}
                  if method in {"retrain", "naive", "ad_extend"} else {})
    r = run(cfg, make_split(cfg, YTR, 0), TR, TE, method)
    for sc in ("full", "image_only", "text_only"):
        assert 0 <= r["final"][sc]["acc"] <= 100
    assert len(r["per_client"]) == 4


def test_fedavg_is_weighted_mean_and_modality_aware_skips_untrained():
    torch.manual_seed(0)
    g = AdapterFusion(10)
    a, b = AdapterFusion(10), AdapterFusion(10)
    spec = get_method("adapter")
    aggregate(g, [a.state_dict(), b.state_dict()], [1, 3], [(True, True), (True, False)], spec)
    w = g.state_dict()
    want = 0.25 * a.state_dict()["fusion.0.weight"] + 0.75 * b.state_dict()["fusion.0.weight"]
    assert torch.allclose(w["fusion.0.weight"], want)
    assert torch.allclose(w["txt_adapter.down.weight"], a.state_dict()["txt_adapter.down.weight"])  # chỉ client có chữ
    assert upload_params(a, (True, False), spec) < upload_params(a, (True, True), spec)


def test_centralized_learns_and_uni_image_ignores_text():
    cfg = cfg_for("K2", **{"fl.rounds": 4})
    s = make_split(cfg, YTR, 0)
    assert run(cfg, s, TR, TE, "centralized")["final"]["full"]["acc"] > 50
    u = run(cfg, s, TR, TE, "uni_image")["final"]
    assert u["full"]["acc"] == u["image_only"]["acc"]


def test_retrain_resets_at_t0():
    cfg = cfg_for("N1", **{"fl.rounds": 4, "schedule.text_from_round": 3})
    r = run(cfg, make_split(cfg, YTR, 0), TR, TE, "retrain")
    acc = {h["round"]: h["full"] for h in r["history"]}
    assert r["t0"] == 3 and len(acc) == 4
