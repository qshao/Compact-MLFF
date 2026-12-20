import pytest
import torch

from force_loss import force_loss


def test_tail_promotes_large_vector_residuals():
    x = torch.arange(1, 193, dtype=torch.float64)[:, None].repeat(1, 3).requires_grad_()
    ref = x.square().mean()
    assert torch.equal(force_loss(x), ref)
    y = force_loss(x, 0.1)
    torch.testing.assert_close(y, 0.9 * ref + 0.1 * x[-10:].square().mean())
    (grad,) = torch.autograd.grad(y, x)
    ratios = grad / (2 * x / x.numel())
    torch.testing.assert_close(ratios[:-10], torch.full_like(ratios[:-10], 0.9))
    torch.testing.assert_close(ratios[-10:], torch.full_like(ratios[-10:], 2.82))


def test_tail_tracks_atoms_instead_of_axes():
    x = torch.tensor(
        [[3.0, 4.0, 0.0], [4.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    r = torch.tensor(
        [[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], dtype=x.dtype
    )
    torch.testing.assert_close(force_loss(x, 1, 0.25), x.new_tensor(25 / 3))
    torch.testing.assert_close(
        force_loss(x, 1, 0.25), force_loss(x.flip(0) @ r, 1, 0.25)
    )
    torch.testing.assert_close(force_loss(x, 0.5, 1), x.square().mean())
    assert torch.autograd.gradcheck(
        lambda f: force_loss(f, 0.1, 0.25), (x.requires_grad_(),)
    )


@pytest.mark.parametrize(
    "weight,fraction",
    [(1.1, 0.05), (-0.1, 0.05), (0.1, 0), (0.1, 1.1), (0.1, float("nan"))],
)
def test_bad_loss_parameters(weight, fraction):
    with pytest.raises(ValueError):
        force_loss(torch.zeros(1, 3), weight, fraction)


def test_tail_force_parameter_gradient_and_resume_guard(tmp_path):
    from compact_mlff.latent import graph

    from decomposition import responses
    from hybrid import HybridWater
    from test_bonding import setup
    from train_study import fit, residuals

    _, atoms = setup("angular")
    model = HybridWater()
    g = graph(atoms, model.config)
    x, c, z, (i, j, s), _ = g
    row = (
        x,
        c,
        z,
        i,
        j,
        s,
        responses(model, g),
        x.new_zeros(()),
        x.new_zeros(x.shape),
        x.new_zeros(()),
        x.new_zeros(x.shape),
    )
    direct = force_loss(model.predict(g, training=True)[1], 0.1)
    cached = force_loss(residuals(model, row, True, False)[1], 0.1)
    torch.testing.assert_close(
        torch.autograd.grad(cached, tuple(model.parameters()), allow_unused=True),
        torch.autograd.grad(direct, tuple(model.parameters()), allow_unused=True),
    )
    sets = {"train": [row], "valid": [row]}
    fit(
        tmp_path,
        "joint",
        37123,
        sets,
        0.0,
        "cpu",
        1,
        capacity="hybrid",
        tail_weight=0.1,
    )
    with pytest.raises(ValueError, match="objective"):
        fit(
            tmp_path,
            "joint",
            37123,
            sets,
            0.0,
            "cpu",
            1,
            capacity="hybrid",
            tail_weight=0.0,
        )
