"""Compact rotation-invariant energy features and periodic ionic electrostatics."""

from dataclasses import dataclass

import numpy as np
import torch
from ase.neighborlist import neighbor_list
from torch import nn
from torchpme import InversePowerLawPotential, PMECalculator


@dataclass(frozen=True)
class Species:
    symbols: tuple = ("Na", "Cl")
    charge: tuple = (1.0, -1.0)
    core: tuple = (1.0, 1.45)


DEFAULT_SPECIES = Species()

def graph(a, species=DEFAULT_SPECIES, cutoff=5.8, device="cpu"):
    kinds = a.get_chemical_symbols()
    if not a.pbc.all() or a.get_volume() <= 0 or len(kinds) == 0:
        raise ValueError("Expected a periodic cell")
    z = np.array([species.symbols.index(k) for k in kinds])
    if abs(np.asarray(species.charge)[z].sum()) > 1e-9:
        raise ValueError("Nonneutral cell")
    i, j, s, d = neighbor_list("ijSd", a, cutoff)
    if not len(i) or d.min() < 1.0:
        raise ValueError("Unphysical contact")
    return tuple(
        torch.as_tensor(v, device=device, dtype=dtype)
        for v, dtype in [
            (a.positions, torch.float64),
            (a.cell.array, torch.float64),
            (z, torch.long),
            (i, torch.long),
            (j, torch.long),
            (s, torch.float64),
        ]
    )


def smooth(r, a, b):
    t = ((r - a) / (b - a)).clamp(0, 1)
    return 1 - t**3 * (10 - 15 * t + 6 * t * t)


class Ionic(nn.Module):
    """Linear atomic cluster expansion with fixed-charge or adaptive Ewald."""

    def __init__(self, species=DEFAULT_SPECIES, cutoff=5.8):
        super().__init__()
        self.species = species
        self.cutoff = cutoff
        n = len(species.symbols)
        self.n = n
        self.register_buffer(
            "formal", torch.tensor(species.charge, dtype=torch.float64)
        )
        self.register_buffer("radii", torch.tensor(species.core, dtype=torch.float64))
        self.register_buffer(
            "centers", torch.linspace(1.7, 5.6, 14, dtype=torch.float64)
        )
        self.register_buffer("shells", torch.linspace(2.2, 5.0, 5, dtype=torch.float64))
        self.register_buffer("ij", torch.triu_indices(n * 5, n * 5))
        self.register_buffer("pairs", torch.triu_indices(n, n))
        self.register_buffer("onehot", torch.eye(n, dtype=torch.float64))
        self.coulomb = PMECalculator(
            InversePowerLawPotential(1, smearing=1.0),
            mesh_spacing=0.55,
            interpolation_nodes=6,
        ).double()
        self.dispersion = PMECalculator(
            InversePowerLawPotential(6, smearing=1.25),
            mesh_spacing=0.55,
            interpolation_nodes=6,
        ).double()
        self.width = self.pairs.shape[1] * 14 + 3 * n * self.ij.shape[1]
        self.register_buffer("coeff", torch.zeros(self.width, dtype=torch.float64))
        self.register_buffer(
            "c6", torch.zeros(self.pairs.shape[1], dtype=torch.float64)
        )
        self.offset = 0.0
        self.mode = "formal"
        self.response = 0.0

    def local(self, x, c, z, i, j, s):
        v = x[j] - x[i] + s @ c
        r = v.norm(dim=1)
        u = v / r[:, None]
        taper = smooth(r, 4.5, self.cutoff)
        contact = self.radii[z[i]] + self.radii[z[j]]
        core = 0.5 * (torch.exp(7 * (contact - r - 0.25)) * smooth(r, 3.4, 4.5)).sum()
        bins = self.n * z[i] + z[j]
        radial = (
            torch.exp(-(((r[:, None] - self.centers) / 0.36) ** 2)) * taper[:, None]
        )
        pairs = (
            r.new_zeros((self.n**2, len(self.centers)))
            .index_add(0, bins, radial)
            .reshape(self.n, self.n, -1)
        )
        p, q = self.pairs
        two = (pairs + pairs.transpose(0, 1))[p, q] / (
            2 * (1 + (p == q).to(r.dtype))[:, None]
        )
        basis = torch.cat(
            [torch.ones_like(r[:, None]), u, u.square(), 2**0.5 * u * u.roll(1, 1)], 1
        )
        weights = (
            torch.exp(-(((r[:, None] - self.shells) / 0.58) ** 2)) * taper[:, None]
        )
        terms = (weights[:, :, None] * basis[:, None, :]).flatten(1)
        m = (
            r.new_zeros((self.n * len(x), 50))
            .index_add(0, self.n * i + z[j], terms)
            .view(len(x), self.n * 5, 10)
        )
        a, b = self.ij
        A, B = m[:, a], m[:, b]
        l0 = A[:, :, 0] * B[:, :, 0]
        l1 = (A[:, :, 1:4] * B[:, :, 1:4]).sum(-1)
        l2 = (A[:, :, 4:] * B[:, :, 4:]).sum(-1) - l0 / 3
        three = self.onehot[z].T @ torch.cat([l0, l1, l2], dim=1)
        f = self.formal[z]
        w = (f[i] * f[j] < 0).to(r.dtype) * smooth(r, 2.75, 3.75)
        cn = r.new_zeros(len(x)).index_add(0, i, w)
        dq = f * torch.tanh((cn - 5) / 3)
        return torch.cat((two.flatten(), three.flatten())), core, dq - dq.mean(), r

    def electro(self, x, c, z, i, j, r, charge):
        # erfc real complement with a smooth terminal switch.
        short = (
            charge[i]
            * charge[j]
            * torch.erfc(r / 2**0.5)
            * smooth(r, 4.8, self.cutoff)
            / r
        ).sum() / 2
        q = charge[:, None]
        potential = self.coulomb(q, c, x, z.new_empty((0, 2)), x.new_empty(0))
        return 14.399645478 * (short + (potential * q).sum())

    def tail(self, x, c, z):
        # Independent species coefficients for the Gaussian long-range r^-6 kernel.
        weights = self.onehot[z]
        p = self.dispersion(weights, c, x, z.new_empty((0, 2)), x.new_empty(0))
        m = weights.T @ p
        a, b = self.pairs
        return -(m + m.T)[a, b] / (1 + (a == b).to(x.dtype))

    def columns(self, x, c, z, i, j, s):
        local, core, dq, r = self.local(x, c, z, i, j, s)
        f = self.formal[z]
        # Electrostatic energy is exactly quadratic in the response parameter.
        e0 = self.electro(x, c, z, i, j, r, f)
        ep = self.electro(x, c, z, i, j, r, f + dq)
        em = self.electro(x, c, z, i, j, r, f - dq)
        return torch.cat(
            (
                local,
                self.tail(x, c, z),
                torch.stack([core, e0, (ep - em) / 2, (ep + em) / 2 - e0]),
            )
        )

    def forward(self, x, c, z, i, j, s):
        local, core, dq, r = self.local(x, c, z, i, j, s)
        e = local @ self.coeff + core
        if self.mode != "local":
            e = e + self.electro(x, c, z, i, j, r, self.formal[z] + self.response * dq)
        if self.mode == "dispersion":
            e = e + self.tail(x, c, z) @ self.c6
        return e

    def predict(self, g):
        x = g[0].detach().requires_grad_()
        e = self(x, *g[1:])
        return e.detach() + self.offset * len(x), -torch.autograd.grad(e, x)[0]
