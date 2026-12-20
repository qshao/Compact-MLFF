"""Synthetic unit test for a blind spot of second-order local moments."""

import math
from pathlib import Path

import torch
from compact_mlff.study.storage import write

from hybrid import restore


def rings(phase):
    # The 6 neighbors see the center only. Even the closest pair exceeds 4 Å.
    angle = torch.arange(3, dtype=torch.float64) * 2 * math.pi / 3
    theta = torch.cat([angle, angle + phase])
    z = torch.tensor([0.65] * 3 + [-0.65] * 3, dtype=theta.dtype)
    rho = math.sqrt(1 - 0.65**2)
    return torch.stack([rho * theta.cos(), rho * theta.sin(), z], dim=1)


def local_features(model, phase):
    u = rings(phase)
    xyz = torch.cat([u.new_zeros((1, 3)), 3.5 * u])
    d = torch.cdist(xyz, xyz)
    i, j = torch.where((d > 0) & (d < 4.0))
    if len(i) != 12:
        raise ValueError("Expected star graph")
    z = torch.tensor([1, 0, 0, 0, 0, 0, 0])
    h, _ = model.encode(z, i, j, xyz[j] - xyz[i], d[i, j])
    cos = u @ u.T
    power = ((5 * cos**3 - 3 * cos) / 2).sum() / 36
    return h, model.energy(h).sum(), power


@torch.no_grad()
def probe(model):
    a, e, p = local_features(model, 0.0)
    b, f, q = local_features(model, math.pi / 3)
    return {
        "kind": "SYNTHETIC_STAR_LOCAL_ONLY",
        "embedding_max_error": float((a - b).abs().max()),
        "local_energy_difference": float((e - f).abs()),
        "p3_aligned": float(p),
        "p3_staggered": float(q),
    }


if __name__ == "__main__":
    result = probe(restore(Path("runs/hybrid-37123/model.pt")).model)
    write("evidence/hybrid/angular_probe.json", result)
    print(result)
