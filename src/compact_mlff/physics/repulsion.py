"""Compact, convex repulsive pair basis with a bounded coordination response."""

import torch

from .ionic_experts import cutoff

KNOTS = (2.15, 2.35, 2.6)
WIDTH = {"pair": 3, "environment": 12, "dense": 12}


def edges(g):
    """Keep one orientation of each Mg-Cl edge, including periodic images."""
    x, c, z, i, j, s = g
    mask = (z[i] == 0) & (z[j] == 1)
    i, j = i[mask], j[mask]
    r = (x[j] - x[i] + s[mask] @ c).norm(dim=1)
    shell = cutoff(r, 2.6, 3.6)
    cn = x.new_zeros(len(x)).index_add(0, i, shell).index_add(0, j, shell)
    # The active pair contributes exactly one to both counts throughout its
    # support. Other neighbors determine all changes in these weights.
    high = 1 - cutoff(cn, x.new_tensor([3.0, 1.0])[z], x.new_tensor([7.0, 4.0])[z])
    return r, high[i], high[j]


def basis(r, m, c, mode):
    power = (r.new_tensor(KNOTS) - r[:, None]).clamp_min(0).pow(3)
    if WIDTH[mode] == 3:
        return power.sum(0)
    weights = torch.stack([(1 - m) * (1 - c), (1 - m) * c, m * (1 - c), m * c], 1)
    return (power.T @ weights).flatten()


def validate(weights, mode):
    if (
        mode not in WIDTH
        or weights.shape != (WIDTH[mode],)
        or not weights.isfinite().all()
        or (weights < 0).any()
    ):
        raise ValueError("Expected finite nonnegative radial weights")


def energy(g, weights, mode, *, fused=False):
    """For fitting use basis directly. Load-time validation is required for inference."""
    if fused:
        from .repulsion_cuda import fused_energy

        return fused_energy(*edges(g), weights, WIDTH[mode])
    return basis(*edges(g), mode) @ weights
