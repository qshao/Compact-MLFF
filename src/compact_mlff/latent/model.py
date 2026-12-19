"""Experimental neutral periodic H/O model. Å, eV and FP64 by default."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
import torchpme
from ase.neighborlist import neighbor_list
from torch import nn

from ..physics.water import validate_water


@dataclass(frozen=True)
class Config:
    cutoff: float = 4.0
    width: int = 32
    rank: int = 2
    electrostatic: bool = True
    repulsion: bool = True
    solver: str = "pme"
    dispersion_cutoff: float = 8.0

    def __post_init__(self):
        if self.solver not in ("ewald", "pme", "finite"):
            raise ValueError("Unknown kernel")
        if not (2 <= self.cutoff <= 8 and 4 <= self.dispersion_cutoff <= 12):
            raise ValueError("Invalid cutoff")
        if (
            type(self.rank) != int
            or not 0 <= self.rank <= 8
            or type(self.width) != int
            or not 4 <= self.width <= 128
        ):
            raise ValueError("Invalid network size")


def graph(atoms, config, device="cpu"):
    validate_water(atoms)
    radius = max(
        config.cutoff,
        config.dispersion_cutoff if config.solver == "finite" and config.rank else 0.0,
    )
    i, j, shift, r = neighbor_list("ijSd", atoms, radius)
    if not np.isfinite(r).all() or np.any(r < 0.35):
        raise ValueError("Invalid atomic contact")

    def tensor(x, dtype=torch.float64):
        return torch.as_tensor(x, dtype=dtype, device=device)

    def edges(mask):
        return (
            tensor(i[mask], torch.long),
            tensor(j[mask], torch.long),
            tensor(shift[mask]),
        )

    return (
        tensor(atoms.positions),
        tensor(atoms.cell.array),
        tensor(atoms.numbers == 8, torch.long),
        edges(r < config.cutoff),
        edges(r < config.dispersion_cutoff) if radius > config.cutoff else None,
    )


def distances(x, cell, edges):
    i, j, shift = edges
    v = x[j] - x[i] + shift.to(cell.dtype) @ cell
    return i, j, v, v.norm(dim=-1)


class LatentWater(nn.Module):
    """Shared scalar and vector moments with independent latent heads."""

    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        self.register_buffer(
            "centers", torch.linspace(0.65, config.cutoff, 16, dtype=torch.float64)
        )
        self.register_buffer("species", torch.eye(2))
        self.encoder = nn.Sequential(
            nn.Linear(66, config.width),
            nn.SiLU(),
            nn.Linear(config.width, config.width),
            nn.SiLU(),
        )
        self.energy = nn.Linear(config.width, 1)
        self.charge = nn.Linear(config.width, 1) if config.electrostatic else None
        self.dispersion = nn.Linear(config.width, config.rank) if config.rank else None
        self.repulsion = nn.Linear(config.width, 2) if config.repulsion else None
        self.solvers = nn.ModuleDict()
        for key, exponent, sigma in [("charge", 1, 1.0), ("dispersion", 6, 1.25)]:
            if getattr(self, key) is None or (
                key == "dispersion" and config.solver == "finite"
            ):
                continue
            pot = torchpme.InversePowerLawPotential(exponent, smearing=sigma)
            self.solvers[key] = (
                torchpme.EwaldCalculator(pot, lr_wavelength=0.95)
                if config.solver == "ewald"
                else torchpme.PMECalculator(
                    pot, mesh_spacing=0.65, interpolation_nodes=6
                )
            )
        self.double()

    def inference_precision(self, precision):
        """Configure a freshly loaded FP64 checkpoint. Never upcast rounded weights."""
        if precision not in ("fp64", "fp32", "neural32", "mesh32"):
            raise ValueError("Unknown latent inference precision")
        if self.centers.dtype != torch.float64 or any(
            s.potential.smearing.dtype != torch.float64 for s in self.solvers.values()
        ):
            raise ValueError("Reload FP64 weights before changing precision")
        if precision == "fp32":
            self.float()
        elif precision == "mesh32":
            self.solvers.float()
        elif precision == "neural32":
            for head in (
                self.encoder,
                self.energy,
                self.charge,
                self.dispersion,
                self.repulsion,
            ):
                if head is not None:
                    head.float()
            self.centers = self.centers.float()
            self.species = self.species.float()
        self._single_geometry = precision == "fp32"
        return self.eval()

    def reciprocal(self, key, weights, cell, x):
        # Only the Gaussian long-range kernel is part of this Hamiltonian.
        # Empty real-space lists intentionally omit the singular complement.
        dtype = self.solvers[key].potential.smearing.dtype
        weights = weights.to(dtype)
        if key == "charge":
            weights = weights - weights.mean()
        cell, x = cell.to(dtype), x.to(dtype)
        potentials = self.solvers[key](
            weights, cell, x, x.new_empty((0, 2), dtype=torch.long), x.new_empty(0)
        )
        return (14.399645478 if key == "charge" else -1.0) * (
            weights * potentials
        ).sum()

    def encode(self, z, i, j, v, r):
        cutoff = self.config.cutoff
        switch = (1 - (r / cutoff) ** 2) ** 3
        phi = torch.exp(-(((r[:, None] - self.centers) / 0.24) ** 2)) * switch[:, None]
        moments = torch.cat([torch.ones_like(r[:, None]), v / r[:, None]], dim=1)
        basis = (phi[:, :, None] * moments[:, None, :]).reshape(-1, 64)
        pooled = (
            basis.new_zeros((2 * len(z), 64))
            .index_add(0, 2 * i + z[j], basis)
            .view(len(z), 32, 4)
        )
        features = torch.cat(
            [self.species[z], pooled[:, :, 0], pooled[:, :, 1:].square().sum(-1)], dim=1
        )
        return self.encoder(features), switch

    def forward(self, x, cell, z, edges, outer):
        if getattr(self, "_single_geometry", False):
            x, cell = x.float(), cell.float()
        i, j, v, r = distances(x, cell, edges)
        dtype = self.centers.dtype
        h, switch = self.encode(z, i, j, v.to(dtype), r.to(dtype))
        parts = {"local": self.energy(h).sum(dtype=x.dtype)}
        if self.charge is not None:
            q = 0.5 * self.charge(h).tanh()
            parts["charge"] = self.reciprocal("charge", q, cell, x)
        if self.repulsion is not None:
            a, b = self.repulsion(h).tanh().unbind(1)
            parts["repulsion"] = (
                0.5
                * (
                    switch * torch.exp(4 + a[i] + a[j] - (5 + 0.5 * (b[i] + b[j])) * r)
                ).sum()
            )
        if self.dispersion is not None:
            d = nn.functional.softplus(self.dispersion(h)) / sqrt(self.config.rank)
            if self.config.solver == "finite":
                u, w, _, length = distances(
                    x, cell, outer if outer is not None else edges
                )
                t = (length - self.config.dispersion_cutoff + 1).clamp(0, 1)
                taper = 1 - t**3 * (10 - 15 * t + 6 * t * t)
                y = 0.5 * (length / 1.25) ** 2
                kernel = (1 - (-y).exp() * (1 + y + 0.5 * y * y)) / length**6
                parts["dispersion"] = (
                    -0.5 * ((d[u] * d[w]).sum(1) * kernel * taper).sum()
                )
            else:
                parts["dispersion"] = self.reciprocal("dispersion", d, cell, x)
        return parts

    def predict(self, frame, *, training=False, stress=False, component=None):
        x, cell, *rest = frame
        x = x.detach().requires_grad_()
        strain = torch.zeros_like(cell, requires_grad=stress)
        deform = torch.eye(3, device=x.device, dtype=x.dtype) + strain
        parts = self(x @ deform, cell @ deform, *rest)
        e = sum(parts.values()) if component is None else parts[component]
        derivatives = torch.autograd.grad(
            e, (x, strain) if stress else (x,), create_graph=training
        )
        s = None
        if stress:
            g = derivatives[1]
            s = (g + g.T) / (2 * cell.det())
        return e, -derivatives[0], s
