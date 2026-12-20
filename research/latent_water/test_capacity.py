import pytest
import torch
from compact_mlff.latent import graph

from accelerated import Engine
from bond_fit import check
from capacity import CASES, CapacityWater
from capacity_audit import audit
from decomposition import responses
from test_bonding import setup


@pytest.mark.parametrize(
    "name,budget", list(zip(CASES, [1500, 5000, 10000, 10000, 25000, 60000]))
)
def test_capacity(name, budget):
    _, a = setup("angular")
    m = CapacityWater(name)
    assert 0.9 * budget <= sum(p.numel() for p in m.parameters()) <= budget
    g = graph(a, m.config)
    x, c, z, (i, j, s), _ = g
    row = (
        x,
        c,
        z,
        i,
        j,
        s,
        responses(m, g),
        x.new_zeros(()),
        x.new_zeros(x.shape),
        0,
        0,
    )
    check(m, a, row)
    energy, force, _ = m.predict(g)
    b = a[[2, 0, 1]]
    b.rotate(43, [1, 2, 3], rotate_cell=True)
    rotated = graph(b, m.config)
    h = m.encode(z, i, j, x[j] - x[i], (x[j] - x[i]).norm(dim=1))[0]
    u, _, zz, (ii, jj, _), _ = rotated
    hh = m.encode(zz, ii, jj, u[jj] - u[ii], (u[jj] - u[ii]).norm(dim=1))[0]
    torch.testing.assert_close(h[[2, 0, 1]], hh)
    if name == "moe":
        report = audit(m, [row])
        assert sum(report["routing"]["mean"]) == pytest.approx(1)
        assert len(report["ablation"]) == 9
    e, f = Engine(m, g).evaluate(g)
    torch.testing.assert_close(energy, e)
    torch.testing.assert_close(force, f)


def test_mixture_force_and_router_derivative():
    _, atoms = setup("angular")
    m = CapacityWater("moe")
    g = graph(atoms, m.config)
    _, force, _ = m.predict(g, training=True)
    router = m.blocks[0].router[0].weight
    derivative = torch.autograd.grad(force[1, 1], router)[0]
    idx = derivative.abs().argmax()
    assert derivative.flatten()[idx].abs() > 1e-9
    eps = 1e-5
    samples = []
    original = router.detach().clone()
    for sign in (1, -1):
        with torch.no_grad():
            router.copy_(original)
            router.flatten()[idx] += sign * eps
        samples.append(m.predict(g)[1][1, 1])
    torch.testing.assert_close(
        (samples[0] - samples[1]) / (2 * eps),
        derivative.flatten()[idx],
        atol=1e-8,
        rtol=1e-5,
    )
    with torch.no_grad():
        router.copy_(original)
    energies = []
    for sign in (1, -1):
        a = atoms.copy()
        a.positions[1, 1] += sign * eps
        energies.append(m.predict(graph(a, m.config))[0])
    torch.testing.assert_close(
        (energies[1] - energies[0]) / (2 * eps), force[1, 1], atol=1e-7, rtol=1e-5
    )


def test_mixture_resume(tmp_path, monkeypatch):
    import train_study
    from capacity import restore

    _, atoms = setup("angular")
    m = CapacityWater("moe")
    g = graph(atoms, m.config)
    x, c, z, (i, j, s), _ = g
    row = (
        x,
        c,
        z,
        i,
        j,
        s,
        responses(m, g),
        x.new_zeros(()),
        x.new_zeros(x.shape),
        x.new_zeros(()),
        x.new_zeros(x.shape),
    )
    sets = {"train": [row], "valid": [row]}

    def run(folder):
        train_study.fit(folder, "joint", 37123, sets, 0.0, "cpu", 2, capacity="moe")
        return restore(folder / "model.pt")

    expected = run(tmp_path / "expected")
    save = train_study.save

    def stop(path, state):
        save(path, state)
        raise InterruptedError

    with monkeypatch.context() as mp:
        mp.setattr(train_study, "save", stop)
        with pytest.raises(InterruptedError):
            run(tmp_path / "restart")
    actual = run(tmp_path / "restart")
    torch.testing.assert_close(
        actual.model.state_dict(), expected.model.state_dict(), atol=0, rtol=0
    )
    assert actual.offset == expected.offset
