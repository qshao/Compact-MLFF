import numpy as np
import pytest
import torch

from force_curriculum import Curriculum, from_training, signature


def test_budget_and_restart():
    rng = np.random.default_rng(12)
    c = Curriculum(np.arange(1270), rng.normal(size=(1270, 6)))
    assert len(c.pool) == 318
    schedule = [c.order(37123, e, 24) for e in range(24)]
    assert np.shape(schedule) == (24, 1270)
    assert all(np.bincount(order).max() <= 2 for order in schedule)
    assert all(len(set(schedule[e])) == 1270 for e in [0, 4, 8, 12, 16, 20, 21, 22, 23])
    report = c.report(37123, 24)
    assert min(report["visits"]) >= 9
    assert report["high_force_fraction"] > 0.30
    assert report == c.report(37123, 24)
    assert report != c.report(37124, 24)
    with pytest.raises(ValueError):
        from_training([], ["valid"], ["train"])


def test_local_signature():
    xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float64
    )
    z = torch.tensor([1, 0, 0])
    i = torch.tensor([0, 0, 1, 2])
    j = torch.tensor([1, 2, 0, 0])
    force = xyz.clone()

    def describe(x):
        return signature(
            (x, torch.eye(3) * 10, z, i, j, torch.zeros(4, 3), None, None, force)
        )

    s, v = describe(xyz)
    assert s == 2
    np.testing.assert_allclose(v, describe(xyz[:, [1, 2, 0]] + 5)[1])
    np.testing.assert_allclose(
        v, describe(xyz + torch.tensor([[0, 0, 0], [0.3, 0, 0], [0, 0, 0]]))[1]
    )
    assert not np.allclose(v, describe(1.1 * xyz)[1])


def test_second_order_limitation():
    from angular_probe import probe
    from hybrid import HybridWater

    d = probe(HybridWater())
    assert d["embedding_max_error"] < 1e-12
    assert d["local_energy_difference"] < 1e-12
    assert abs(d["p3_aligned"] - d["p3_staggered"]) > 0.01
