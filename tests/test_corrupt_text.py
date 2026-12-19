import numpy as np
import torch

from mmfl.data.features import FeatureSet, corrupt_text


def _fs(n=400, c=5):
    rng = np.random.default_rng(0)
    y = torch.from_numpy(rng.integers(0, c, n))
    txt = torch.eye(c)[y] + 0.01 * torch.randn(n, c)
    return FeatureSet(torch.randn(n, 4), txt, y, c)


def test_zero_is_identity():
    fs = _fs()
    assert corrupt_text(fs, 0.0) is fs


def test_fraction_and_wrong_class():
    fs = _fs()
    out = corrupt_text(fs, 0.5)
    changed = (out.txt != fs.txt).any(1)
    assert 0.4 < changed.float().mean() < 0.6
    # chữ bị thay mang thông tin của lớp KHÁC
    assert (out.txt[changed].argmax(1) != fs.y[changed]).all()
    assert torch.equal(out.img, fs.img) and torch.equal(out.y, fs.y)


def test_deterministic():
    fs = _fs()
    assert torch.equal(corrupt_text(fs, 0.3).txt, corrupt_text(fs, 0.3).txt)


def test_diagnostics_in_history():
    import yaml

    from mmfl.data.splits import make_split
    from mmfl.fl.simulator import run

    cfg = yaml.safe_load(open("configs/default.yaml"))
    cfg["fl"]["rounds"] = 3
    cfg["fl"]["num_clients"] = 4
    cfg["schedule"] = {"text_from_round": 2, "text_client_rate": 0.5}
    fs = _fs(n=800, c=5)
    fs = FeatureSet(torch.randn(800, 512), torch.randn(800, 512), fs.y, 5)
    split = make_split(cfg, fs.y.numpy(), 0)
    res = run(cfg, split, fs, fs, "naive")
    h = res["history"]
    assert all("txt_share" in x for x in h)
    assert "upd_cos" not in h[0] and "upd_cos" in h[-1]  # chỉ có khi cả hai nhóm client cùng tồn tại
    assert -1 <= h[-1]["upd_cos"] <= 1


def test_deterministic_mode_repeats_exactly(monkeypatch):
    import yaml

    from mmfl.data.splits import make_split
    from mmfl.fl.simulator import run
    from mmfl.utils.seed import set_seed

    cfg = yaml.safe_load(open("configs/default.yaml"))
    cfg["fl"]["rounds"] = 2
    cfg["fl"]["num_clients"] = 4
    y = torch.from_numpy(np.random.default_rng(0).integers(0, 5, 400))
    fs = FeatureSet(torch.randn(400, 512), torch.randn(400, 512), y, 5)
    out = []
    for _ in range(2):
        set_seed(0, deterministic=True)
        res = run(cfg, make_split(cfg, y.numpy(), 0), fs, fs, "adapter")
        out.append(res["final"]["full"]["acc"])
    assert out[0] == out[1]
