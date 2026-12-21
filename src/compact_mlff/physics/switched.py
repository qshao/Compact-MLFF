"""Conservative local MgCl2 refinements with compact support."""

import torch

from .ionic_experts import cutoff


def guard(r):
    """Additional energy per unordered like-ion pair in eV."""
    return 40 * (2.1 - r).clamp_min(0) ** 4


def local(g, mode):
    """Return like core, inverse-alpha increment, features and support masks."""
    if mode not in ("guarded", "short", "adaptive", "dense"):
        raise ValueError("Unknown refinement")
    x, c, z, i, j, s = g
    d = x[j] - x[i] + s @ c
    r = d.norm(dim=1)
    same = z[i] == z[j]
    core = guard(r[same]).sum() / 2
    keep = (~same) & (r < 3.6)
    i, j, d, r = i[keep], j[keep], d[keep], r[keep]

    def pool(v):
        return x.new_zeros(len(x)).index_add(0, i, v)

    shell = cutoff(r, 2.6, 3.6)
    cn = pool(shell) - x.new_tensor([5.0, 2.5])[z]
    overlap = pool(cutoff(r, 2.05, 2.65))
    damp = 0.08 * overlap / (1 + overlap)
    limit = 2.65 if mode == "guarded" else 2.38
    pair = (z[i] == 0) & (r < limit)
    dist = r[pair]
    switch = cutoff(dist, 2.05, limit)
    edge = switch[:, None] * torch.exp(
        (2.15 - dist[:, None]) * x.new_tensor([3.0, 6.0, 9.0])
    )
    env = torch.stack([torch.ones_like(dist), cn[i[pair]], cn[j[pair]]], 1)
    rep = (edge.T @ env).flatten()
    short = pool((r < limit).to(x)) > 0
    if mode in ("guarded", "short"):
        return core, damp, rep, short, torch.zeros_like(cn)
    # Activate on compressed contacts or unusual coordination. Smooth union
    # avoids selecting a single closest neighbor at distance ties.
    crowd = 1 - cutoff(pool(cutoff(r, 2.02, 2.22)), 0.0, 1.0)
    unusual = 1 - cutoff(cn.square(), 1.0, 4.0)
    gate = 1 - (1 - crowd) * (1 - unusual)
    if mode == "dense":
        gate = torch.ones_like(gate)
    active = gate > 0
    mask = active[i]
    ids = active.long().cumsum(0)[i[mask]] - 1
    u = d[mask] / r[mask, None]
    weights = shell[mask]
    angular = []
    centers = z[active]
    delta = cn[active]

    def moment(v):
        return x.new_zeros((len(centers), *v.shape[1:])).index_add(0, ids, v)

    for w in (weights, weights * torch.exp(-4 * (r[mask] - 2.25).square())):
        a = w[:, None] * u
        b = a[:, :, None] * u[:, None, :]
        m = moment(a)
        Q = moment(b)
        T = moment(b[:, :, :, None] * u[:, None, None, :])
        v = m.square().sum(1)
        quad = Q.square().sum((1, 2))
        octu = T.square().sum((1, 2, 3))
        mixed = ((Q @ m[:, :, None]).squeeze(-1) * m).sum(1)
        basis = torch.stack(
            [
                octu,
                delta * octu,
                delta * v,
                delta * quad,
                mixed,
                v.square(),
                quad.square(),
                delta**3,
            ],
            1,
        )
        angular.append(
            x.new_zeros((2, 8))
            .index_add(0, centers, gate[active, None] * basis)
            .flatten()
        )
    return core, damp, torch.cat([rep, *angular]), short, gate
