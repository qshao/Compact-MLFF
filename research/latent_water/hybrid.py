"""Learned radial correlations and physically guided local energy experts."""

from math import sqrt

import torch
from compact_mlff.latent import LatentCalculator
from torch import nn

from capacity import CapacityWater
from physical_moe import REGIMES, PhysicalRouter, WaterRegimes


class HybridEnergy(nn.Module):
    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline
        self.router = PhysicalRouter()
        self.logits = nn.Linear(88, 4)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(88, 48), nn.SiLU(), nn.Linear(48, 1))
            for _ in REGIMES
        )

    def forward(self, x):
        latent = x[:, :88]
        prior = self.router(x[:, 88:])
        # Give rare experts a gradient on ordinary sites. Bounded log corrections.
        weights = (0.9 * prior + 0.025) * (1.5 * self.logits(latent).tanh()).exp()
        weights = weights / weights.sum(1, keepdim=True)
        corrections = torch.cat([expert(latent) for expert in self.experts], 1)
        return self.baseline(latent[:, :85]) + (weights * corrections).sum(
            1, keepdim=True
        )


class Projection(nn.Sequential):
    def forward(self, x):
        return super().forward(x[:, :85])


class HybridWater(CapacityWater):
    def __init__(self):
        super().__init__("l")
        self.name = "hybrid"
        self.regimes = WaterRegimes()
        self.energy = HybridEnergy(self.energy)
        self.charge = Projection(self.charge)
        self.dispersion = Projection(self.dispersion)
        self.mix = nn.Linear(32, 48, bias=False)
        self.encoder[0] = nn.Linear(98 + 48, 85)
        self.double()

    def encode(self, z, i, j, v, r):
        taper = (1 - (r / self.config.cutoff).square()) ** 3
        phi = torch.exp(-(((r[:, None] - self.centers) / 0.24) ** 2)) * taper[:, None]
        u = v / r[:, None]
        basis = torch.cat(
            [torch.ones_like(r[:, None]), u, u.square(), sqrt(2) * u * u.roll(1, 1)], 1
        )
        edge = (phi[:, :, None] * basis[:, None, :]).flatten(1)
        moments = (
            edge.new_zeros((2 * len(z), 160))
            .index_add(0, 2 * i + z[j], edge)
            .view(len(z), 32, 10)
        )
        scalar = moments[:, :, 0]
        vector = moments[:, :, 1:4].square().sum(-1)
        quad = moments[:, :, 4:].square().sum(-1) - scalar.square() / 3
        # Mix radial and species bins before contraction, retaining angular correlations.
        a, b = self.mix(moments.transpose(1, 2)).chunk(2, dim=-1)
        cross1 = (a[:, 1:4] * b[:, 1:4]).sum(1)
        cross2 = (a[:, 4:] * b[:, 4:]).sum(1) - a[:, 0] * b[:, 0] / 3
        h = self.encoder(
            torch.cat(
                [self.species[z], scalar, vector, quad, cross1.asinh(), cross2.asinh()],
                1,
            )
        )
        msg = self.source(h)[j] * self.filter(phi)
        h = h + self.message(msg.new_zeros((len(z), 8)).index_add(0, i, msg))
        h = h + self.blocks[0](h)
        return torch.cat(
            [h, self.charge(h).tanh(), self.dispersion(h), self.regimes(z, i, j, r)], 1
        ), taper


def restore(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["capacity"] != "hybrid":
        raise ValueError("Expected a hybrid checkpoint")
    model = HybridWater()
    model.load_state_dict(state["weights"])
    return LatentCalculator(model.to(device).eval(), state["offset"])
