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
