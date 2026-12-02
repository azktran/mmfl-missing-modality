import numpy as np

from mmfl.data.partition import dirichlet_partition, iid_partition, missing_clients
from mmfl.fl.aggregate import fedavg


def test_iid_covers_all_samples():
    parts = iid_partition(100, 10, seed=0)
    assert sorted(np.concatenate(parts).tolist()) == list(range(100))


def test_dirichlet_covers_all_samples_and_is_reproducible():
    labels = np.repeat(np.arange(5), 40)
    a = dirichlet_partition(labels, 10, alpha=0.5, seed=1)
    b = dirichlet_partition(labels, 10, alpha=0.5, seed=1)
    assert sorted(np.concatenate(a).tolist()) == list(range(200))
    assert all((x == y).all() for x, y in zip(a, b, strict=True))


def test_missing_clients_rate():
    out = missing_clients(10, 0.3, "mixed", seed=0)
    assert len(out) == 3
    assert {m for v in out.values() for m in v} <= {"text", "image"}


def test_fedavg_weighted_mean():
    w1 = [np.array([0.0, 0.0])]
    w2 = [np.array([3.0, 3.0])]
    out = fedavg([w1, w2], [1, 2])
    assert np.allclose(out[0], [2.0, 2.0])
