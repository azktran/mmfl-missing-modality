import torch

from mmfl.models.reference import AdapterFusion, ResidualAdapter, count_params, modality_dropout


def test_shapes_and_params():
    m = AdapterFusion(101)
    out = m(torch.randn(4, 512), torch.randn(4, 512), torch.ones(4, 2))
    assert out.shape == (4, 101)
    assert count_params(m) == 421_093


def test_near_identity_adapter_is_identity_at_init():
    x = torch.randn(3, 512)
    assert torch.allclose(ResidualAdapter()(x), x)


def test_dropout_never_hides_both_and_skips_partial_rows():
    g = torch.Generator().manual_seed(0)
    mask = torch.tensor([[1.0, 1.0]] * 500 + [[1.0, 0.0]] * 500)
    out = modality_dropout(mask, 1.0, g)
    assert (out.sum(1) >= 1).all()
    assert torch.equal(out[500:], mask[500:])      # mẫu đã thiếu thì không bị ẩn thêm
    assert (out[:500].sum(1) == 1).all()           # p = 1: mọi mẫu đủ đều bị ẩn đúng một modality
