"""Symmetric spline energies for like-ion pairs in binary ionic melts."""

import torch

from .ionic_experts import cutoff

KNOTS = ((2.45, 2.90, 3.35), (2.65, 3.05, 3.45))


def features(g):
    """Each pair's endpoint environments count only the opposite species."""
    x, c, z, i, j, s = g
    r = (x[j] - x[i] + s @ c).norm(dim=1)
    same = z[i] == z[j]
    cn = x.new_zeros(len(x)).index_add(0, i, cutoff(r, 2.6, 3.6) * (~same))
    h = 1 - cutoff(cn, x.new_tensor([3.0, 1.0])[z], x.new_tensor([7.0, 4.0])[z])
    out = []
    for species, knots in enumerate(KNOTS):
        mask = same & (z[i] == species)
        a, b = h[i[mask]], h[j[mask]]
        env = torch.stack([(1 - a) * (1 - b), a * (1 - b) + (1 - a) * b, a * b], 1)
        radial = (r.new_tensor(knots) - r[mask, None]).clamp_min(0).pow(3)
        out.append((radial.T @ env).flatten() / 2)
    return torch.stack(out)


def validate(w):
    if w.shape != (2, 9) or not w.isfinite().all() or (w < 0).any():
        raise ValueError("Invalid like-ion coefficients")
