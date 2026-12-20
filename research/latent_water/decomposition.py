"""Exact first-order PME responses at fixed training geometries, never for MD."""

from math import sqrt
import torch
from compact_mlff.latent.model import distances
from torchpme.lib.kvectors import get_ns_mesh


def responses(model, g):
    x, cell = g[:2]
    n = len(x)
    result = []
    for name, factor in [("charge", 14.399645478), ("dispersion", -1.0)]:
        solver = model.solvers[name]
        ns = get_ns_mesh(cell, solver.mesh_spacing)
        size = tuple(ns.tolist())
        interp = solver.mesh_interpolator
        interp.update(cell, ns)
        op = solver.kspace_filter
        op.update(cell, ns)

        # Every assignment column depends only on its own atom.
        def assign(pos):
            interp.compute_weights(pos)
            w = interp.interpolation_weights
            return (
                w[interp.x_shifts, :, 0]
                * w[interp.y_shifts, :, 1]
                * w[interp.z_shifts, :, 2]
            )

        w = assign(x)
        dw = torch.stack(
            [
                torch.func.jvp(assign, (x,), (v.expand_as(x),))[1]
                for v in torch.eye(3, device=x.device, dtype=x.dtype)
            ],
            -1,
        )
        index = (interp.x_indices * size[1] + interp.y_indices) * size[
            2
        ] + interp.z_indices
        block = []
        for ids in index.T.split(32):
            rho = x.new_zeros((len(ids), *size))
            start = len(block) * 32
            rho.flatten(1).scatter_add_(1, ids, w.T[start : start + len(ids)])
            phi = op(rho).flatten(1)[:, index] / cell.det()
            block.append(
                torch.einsum("jsi,sik->ijk", phi, torch.cat([w.unsqueeze(-1), dw], -1))
            )
        response = torch.cat(block, 1)
        response[:, :, 0].diagonal().sub_(solver.potential.self_contribution())
        result.append(response * factor)
    return torch.stack(result).contiguous()


def fields(model, x, cell, z, edges, response):
    """Return energies with exact values and first position derivatives at x."""
    i, j, v, r = distances(x, cell, edges)
    h, _ = model.encode(z, i, j, v, r.clamp_max(model.config.cutoff))
    q = 0.5 * model.charge(h).tanh()
    params = [q - q.mean()]
    if model.dispersion is not None:
        params.append(
            torch.nn.functional.softplus(model.dispersion(h)) / sqrt(model.config.rank)
        )
    parts = [model.energy(h).sum()]
    for weights, k in zip(params, response.unbind(0)):
        # Half-count symmetric energy. Differentiating the two equivalent
        # interpolation slots cancels that half for the explicit position term.
        values = torch.einsum("ijk,jc->ikc", k, weights)
        density = (values * weights[:, None, :]).sum(-1)
        parts.append(
            0.5 * density[:, 0].sum() + ((x - x.detach()) * density[:, 1:]).sum()
        )
    return parts


def parity(model, g, response):
    x, cell, z, edges, _ = g
    x = x.detach().requires_grad_()
    y = fields(model, x, cell, z, edges, response)
    direct = model(x, cell, z, edges, None)
    deviations = {}
    for key, a in zip(("local", "charge", "dispersion"), y):
        b = direct[key]

        def grad(e):
            return torch.autograd.grad(e, x, create_graph=True, retain_graph=True)[0]

        u, v = grad(a), grad(b)
        deviations[key] = [
            float((a - b).detach().abs()),
            float((u - v).detach().abs().max()),
        ]

    def training_gradient(e):
        loss = grad(e).square().mean() + 0.02 * e.square()
        return torch.cat(
            [t.flatten() for t in torch.autograd.grad(loss, tuple(model.parameters()))]
        )

    deviations["training_gradient"] = [
        float(
            (training_gradient(sum(y)) - training_gradient(sum(direct.values())))
            .abs()
            .max()
        )
    ]
    if not all(d < 1.0e-8 for vals in deviations.values() for d in vals):
        raise ValueError(deviations)
    return deviations
