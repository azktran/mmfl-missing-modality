import numpy as np
import pytest
import torch

from mmfl.data.features import FeatureSet
from mmfl.data.splits import make_split
from mmfl.fl.simulator import run
from mmfl.utils.config import load_config


def make(n, seed, C=6):
    g = torch.Generator().manual_seed(seed)
    yp = torch.randint(0, C, (n,), generator=g)
    y = torch.zeros(n, C)
    y[torch.arange(n), yp] = 1
    extra = torch.randint(0, C, (n,), generator=g)
    y[torch.arange(n), extra] = 1                      # 1–2 nhãn mỗi mẫu
    ci = torch.randn(C, 512, generator=torch.Generator().manual_seed(9))
    ct = torch.randn(C, 512, generator=torch.Generator().manual_seed(10))
    img = torch.nn.functional.normalize(0.5 * (y @ ci) + torch.randn(n, 512, generator=g), dim=1)
    txt = torch.nn.functional.normalize(0.8 * (y @ ct) + torch.randn(n, 512, generator=g), dim=1)
    return FeatureSet(img, txt, y, C, True, yp)


TR, TE = make(800, 0), make(200, 1)


@pytest.mark.parametrize("method,scen", [("fedavg", "K2"), ("adapter", "K2"), ("pmcmfl", "K2"),
                                         ("meta_adapter", "K2"), ("ad_extend", "N1"), ("local", "K2")])
def test_multilabel_runs(method, scen):
    ov = {"fl.rounds": 3, "fl.num_clients": 4}
    if scen == "N1":
        ov["schedule.text_from_round"] = 2
    cfg = load_config(f"configs/exp/{scen}.yaml", ov)
    r = run(cfg, make_split(cfg, TR.yp.numpy(), 0), TR, TE, method)
    assert r["metric"] == "micro_f1"
    assert 0 <= r["final"]["full"]["acc"] <= 100 and len(r["per_client"]) == 4


def test_multilabel_learns():
    cfg = load_config("configs/exp/K0.yaml", {"fl.rounds": 5, "fl.num_clients": 4, "train.lr": 0.003})
    r = run(cfg, make_split(cfg, TR.yp.numpy(), 0), TR, TE, "fedavg")
    assert r["final"]["full"]["acc"] > 50      # micro-F1 xa hơn đoán bừa
