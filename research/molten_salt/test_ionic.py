import numpy as np
import pytest
import torch

from ion_fit import ARMS, base, design
from ion_model import Ionic, graph
from salt_common import crystal


def test_columns():
    a = crystal()
    a.rattle(0.12, seed=2)
    m = Ionic()
    g = graph(a)
    X = design(m, g)
    torch.manual_seed(187)
    m.coeff.normal_(std=0.01)
    for arm in ARMS:
        m.mode = arm
        m.response = -0.075 if arm in ("adaptive", "dispersion") else 0.0
        if arm == "dispersion":
            m.c6.fill_(5.0)
        w = np.r_[m.coeff.numpy(), m.c6.numpy()]
        e, f = m.predict(g)
        np.testing.assert_allclose(
            X[:, : len(w)] @ w + base(X[None], arm, m.response)[0],
            np.r_[float(e), f.flatten().numpy()],
            atol=1e-8,
        )
        pert = []
        for sign in (-1, 1):
            b = a.copy()
            b.positions[3, 1] += sign * 1e-5
            pert.append(m.predict(graph(b))[0].item())
        assert (pert[0] - pert[1]) / 2e-5 == pytest.approx(f[3, 1].item(), abs=1e-5)


def test_domain():
    a = crystal()
    m = Ionic()
    e = m.predict(graph(a))[0].item()
    madelung = -1.74756459 * 14.399645478 * 32 / (a.cell[0, 0] / 4)
    # The tapered core adds a small positive correction.
    assert abs(e - madelung) / len(a) < 0.01
    with pytest.raises(ValueError):
        graph(a[1:])
    a.positions[0] = a.positions[1]
    with pytest.raises(ValueError):
        graph(a)


def test_grouped_fit():
    from ion_fit import fit_arm, residual

    m = Ionic()
    rng = np.random.default_rng(491)
    groups = np.repeat(np.arange(3), 2)
    w = rng.normal(size=m.width)
    X = rng.normal(size=(len(groups), 193, m.width + 7))
    y = base(X, "adaptive", 0.075) + X[:, :, : m.width] @ w
    y[:, 0] += 123 * 64
    fit = fit_arm(X, y, groups, "adaptive", m)
    assert fit["response"] == 0.075
    d = residual(
        X,
        y,
        "adaptive",
        fit["response"],
        (np.asarray(fit["weights"]), fit["offset"]),
        64,
    )
    assert abs(d[:, 0].mean()) < 1e-9 and np.mean(d[:, 1:] ** 2) ** 0.5 < 0.001
    with pytest.raises(ValueError):
        fit_arm(X, y, groups * 0, "adaptive", m)

def test_second_periodic_image():
    from ase.neighborlist import neighbor_list

    from mixtures import edges
    a=crystal()
    a.set_cell(np.eye(3)*11.69,scale_atoms=True)
    a.rattle(.15)
    ij,s=edges(a.positions,11.69,6.,1.)
    i,j,shifts=neighbor_list("ijS",a,6.)
    assert len(set(zip(i,j)))<len(i)
    assert sorted(map(tuple,np.c_[ij.T,s]))==sorted(map(tuple,np.c_[i,j,shifts]))
