"""Smooth MgCl2 expert energies. Stationary derivatives support forces only."""

from copy import copy

import torch

from .ionic_response import COULOMB

MODES = ("compression", "electrostatic", "coordination", "combined")


def cutoff(r, lo, hi):
    t = ((r - lo) / (hi - lo)).clamp(0, 1)
    return 1 - t**3 * (10 - 15 * t + 6 * t * t)


def environments(g):
    """Directed unlike neighbors, with a complete neighbor list to >= 3.6 Å."""
    x, c, z, i, j, s = g
    mask = z[i] != z[j]
    i, j = i[mask], j[mask]
    d = x[j] - x[i] + s[mask] @ c
    r = d.norm(dim=1)
    u = d / r[:, None]

    def pool(v):
        return x.new_zeros((len(x), *v.shape[1:])).index_add(0, i, v)

    shell = cutoff(r, 2.6, 3.6)
    cn = pool(shell)
    centered = cn - x.new_tensor([5.0, 2.5])[z]
    close = cutoff(r, 2.05, 2.65)
    overlap = pool(close)
    # A short contact increases inverse polarizability. Bound the increment.
    damp = 0.08 * overlap / (1 + overlap)
    chi = 0.04 * torch.tanh(centered / 2) * (1 - 2 * z)
    rep = []
    mg = z == 0
    for rate in (3.0, 6.0, 9.0):
        edge = close * torch.exp(rate * (2.15 - r))
        weight = pool(edge)
        rep.extend(
            [
                weight[mg].sum(),
                (weight[mg] * centered[mg]).sum(),
                (weight[~mg] * centered[~mg]).sum(),
            ]
        )
    angular = []
    # Cartesian moment contractions equal sums of powers of neighbor angle cosines.
    for w in (shell, shell * torch.exp(-4 * (r - 2.25).square())):
        m = pool(w[:, None] * u)
        Q = pool(w[:, None, None] * u[:, :, None] * u[:, None, :])
        T = pool(
            w[:, None, None, None]
            * u[:, :, None, None]
            * u[:, None, :, None]
            * u[:, None, None, :]
        )
        v = m.square().sum(1)
        quad = Q.square().sum((1, 2))
        octupole = T.square().sum((1, 2, 3))
        mixed = torch.einsum("ni,nij,nj->n", m, Q, m)
        for group in (mg, ~mg):
            angular.extend(
                [
                    f[group].sum()
                    for f in (
                        octupole,
                        centered * octupole,
                        centered * v,
                        centered * quad,
                        mixed,
                        v.square(),
                        quad.square(),
                        centered**3,
                    )
                ]
            )
    return damp, chi, torch.stack(rep), torch.stack(angular)


def stationary(base, damp, chi):
    """Joint constrained minimization with spatially varying dipole cost and charge bias."""
    solver = copy(base)
    n = base.n
    delta = damp.repeat_interleave(3)
    solver.diagonal = base.diagonal + delta.detach()
    solver.rhs = base.rhs.clone()
    solver.rhs[:n] -= base.project @ chi.detach()
    e, dq, mu, res = solver.solve(hardness=8.0)
    # Response.solve detaches the diagonal cost. Restore its explicit derivative.
    e = e + COULOMB * (
        chi @ dq + 0.5 * ((delta - delta.detach()) @ mu.flatten().square())
    )
    return e, dq, mu, res


def branches(g, base, mode):
    damp, chi, rep, angles = environments(g)
    if mode not in MODES:
        raise ValueError("Unknown expert")
    use_rep = mode in ("compression", "combined")
    use_charge = mode in ("electrostatic", "combined")
    e, dq, mu, res = stationary(
        base, damp if use_rep else damp * 0, chi if use_charge else chi * 0
    )
    features = torch.cat(
        [
            rep if use_rep else rep[:0],
            angles if mode in ("coordination", "combined") else angles[:0],
        ]
    )
    return e, features, dq, mu, res
