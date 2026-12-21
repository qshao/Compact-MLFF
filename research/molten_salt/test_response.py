import pytest
import torch

from ion_model import Species, graph
from polarization import Induction
from salts import MATERIALS, inorganic


def test_response():
    a, _, _ = inorganic(MATERIALS[0], 8304)
    a.rattle(0.15)
    spec = Species(("Mg", "Cl"), (2.0, -1.0), (0.8, 1.45))
    x, c, z, *_ = graph(a, spec)
    x.requires_grad_()
    q = torch.tensor(spec.charge, dtype=x.dtype)[z]
    alpha = torch.tensor([0.08, 2.0], dtype=x.dtype)[z]
    response = Induction(c, limit=5)
    e, _mu, r, n = response(x, q, alpha, 32)
    assert r < 1e-9 and n < 32 and e < 0 and e <= response(x, q, alpha)[0]
    g = torch.autograd.grad(e, x)[0]
    assert g.sum(0).abs().max() < 1e-9
    torch.testing.assert_close(response(x + c[0], q, alpha, 32)[0], e)
    dx = torch.zeros_like(x)
    dx[2, 0] = 1e-5
    for steps in (1, 3, 32):
        energy = response(x, q, alpha, steps)[0]
        grad = torch.autograd.grad(energy, x)[0]
        fd = (
            response(x.detach() + dx, q, alpha, steps)[0]
            - response(x.detach() - dx, q, alpha, steps)[0]
        ) / 2e-5
        torch.testing.assert_close(grad[2, 0], fd, atol=1e-7, rtol=1e-5)
    with pytest.raises(ValueError):
        response(x, q, alpha * 20)
    with pytest.raises(ValueError):
        response(x, q + 1, alpha)
