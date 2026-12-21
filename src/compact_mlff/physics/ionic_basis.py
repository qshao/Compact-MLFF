"""One directed ASE graph and two angular resolutions for the MgCl₂ pilot."""

import numpy as np
import torch
from ase.neighborlist import neighbor_list

from .ionic_experts import cutoff


def graph(atoms, device):
    numbers = atoms.numbers
    if (
        not len(numbers)
        or not atoms.pbc.all()
        or not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
        or np.linalg.det(atoms.cell.array) <= 0
        or not np.isin(numbers, [12, 17]).all()
        or np.count_nonzero(numbers == 12) * 3 != len(numbers)
    ):
        raise ValueError("Need neutral periodic MgCl2 and a right-handed cell")
    i, j, s, d = neighbor_list("ijSd", atoms, 5.8)
    if not len(i) or d.min() < 1.0:
        raise ValueError("Unphysical contact or empty graph")
    x, c, z, i, j, s = (
        torch.as_tensor(v, device=device, dtype=t)
        for v, t in [
            (atoms.positions, torch.double),
            (atoms.cell.array, torch.double),
            (numbers == 17, torch.long),
            (i, torch.long),
            (j, torch.long),
            (s, torch.double),
        ]
    )
    return x.requires_grad_(), c, z, i, j, s


def _angular(x, z, i, j, r, basis, taper, shells):
    weights = torch.exp(-(((r[:, None] - shells) / 0.58) ** 2)) * taper
    terms = (weights[:, :, None] * basis[:, None, :]).flatten(1)
    m = (
        r.new_zeros((2 * len(x), 50))
        .index_add(0, 2 * i + z[j], terms)
        .view(len(x), 10, 10)
    )
    a, b = torch.triu_indices(10, 10, device=x.device)
    left, right = m[:, a], m[:, b]
    l0 = left[:, :, 0] * right[:, :, 0]
    l1 = (left[:, :, 1:4] * right[:, :, 1:4]).sum(-1)
    l2 = (left[:, :, 4:] * right[:, :, 4:]).sum(-1) - l0 / 3
    species = torch.eye(2, dtype=x.dtype, device=x.device)[z]
    return (species.T @ torch.cat([l0, l1, l2], dim=1)).flatten()


def local(g, decay):
    """Return 42 radial and 2 × 330 angular features, three cores and distances."""
    x, c, z, i, j, s = g
    v = x[j] - x[i] + s @ c
    r = v.norm(dim=1)
    u = v / r[:, None]
    taper = cutoff(r, 4.5, 5.8)[:, None]
    radii = x.new_tensor([0.80, 1.45])[z]
    core = (
        0.5 * torch.exp((radii[i] + radii[j] - 0.25 - r) * decay) * cutoff(r, 3.4, 4.5)
    )
    cores = x.new_zeros(3).index_add(0, z[i] + z[j], core)
    centers = torch.linspace(1.7, 5.6, 14, dtype=x.dtype, device=x.device)
    radial = torch.exp(-(((r[:, None] - centers) / 0.36) ** 2)) * taper
    two = x.new_zeros((3, 14)).index_add(0, z[i] + z[j], radial) * 0.5
    basis = torch.cat(
        [torch.ones_like(r[:, None]), u, u.square(), 2**0.5 * u * u.roll(1, 1)], 1
    )
    shells = torch.linspace(2.2, 5.0, 5, dtype=x.dtype, device=x.device)
    angular = [_angular(x, z, i, j, r, basis, taper, h) for h in (shells, shells - 0.3)]
    return torch.cat([two.flatten(), *angular]), cores, r
