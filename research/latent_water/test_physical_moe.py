import pytest
import torch
from compact_mlff.latent import graph

from accelerated import Engine
from bond_fit import check
from decomposition import responses
from physical_moe import PhysicalRouter, PhysicalWater, WaterRegimes
from test_bonding import setup


@pytest.mark.parametrize(
    "species,radii,dominant",
    [
        ([0, 1], [0.97], 0),
        ([0, 1], [1.12], 1),
        ([0, 1, 1], [1.28, 1.28], 2),
        ([1, 0, 0, 1], [0.97, 0.97, 2.1], 3),
    ],
)
def test_routes(species, radii, dominant):
    r = torch.tensor(radii, dtype=torch.double, requires_grad=True)
    z = torch.tensor(species)
    j = torch.arange(1, len(species))
    d = WaterRegimes()(z, torch.zeros_like(j), j, r)
    p = PhysicalRouter()(d)
    torch.testing.assert_close(p.sum(1), torch.ones(len(z), dtype=r.dtype))
    assert p[0].argmax() == dominant
    assert p.min() >= 0
    assert torch.isfinite(torch.autograd.grad(p[0, dominant], r)[0]).all()


@pytest.mark.parametrize("name", ["physical", "uniform"])
def test_physical_moe(name):
    _, a = setup("angular")
    m = PhysicalWater(name)
    assert sum(p.numel() for p in m.parameters()) == 9901
    g = graph(a, m.config)
    x, c, z, (i, j, s), _ = g
    check(m, a, (x, c, z, i, j, s, responses(m, g)))
    e, f, _ = m.predict(g)
    eps = 1e-5
    energies = []
    for sign in (1, -1):
        b = a.copy()
        b.positions[1, 1] += sign * eps
        energies.append(m.predict(graph(b, m.config))[0])
    torch.testing.assert_close(
        (energies[1] - energies[0]) / (2 * eps), f[1, 1], atol=1e-7, rtol=1e-5
    )
    b = a[[2, 0, 1]]
    b.positions[0] += b.cell[0]
    torch.testing.assert_close(m.predict(graph(b, m.config))[0], e)
    fast = Engine(m, g).evaluate(g)
    torch.testing.assert_close(fast, (e, f))
