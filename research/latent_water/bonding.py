"""Continuous O-H interactions for neutral periodic H/O research models."""

from math import cos, radians

import torch
from torch import nn

from compact_mlff.latent import Config, LatentCalculator, LatentWater
from compact_mlff.latent.model import distances

VARIANTS = ("morse", "order", "angular")


def switch(r, start, end):
    t = ((r - start) / (end - start)).clamp(0.0, 1.0)
    return 1.0 - t**3 * (10.0 - 15.0 * t + 6.0 * t * t)


class BondWater(LatentWater):
    def __init__(self, kind):
        if kind not in VARIANTS:
            raise ValueError("Unknown bond model")
        super().__init__(Config(width=16, rank=1, repulsion=False))
        self.kind = kind
        # Each endpoint predicts bounded corrections from local coordination.
        self.modulation = nn.Linear(3, 3, dtype=torch.float64)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        if kind != "morse":
            self.penalty = nn.Parameter(torch.tensor(-2.0, dtype=torch.float64))
        if kind == "angular":
            self.bend = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def bonds(self, z, i, j, v, r):
        def pool(value):
            return value.new_zeros((len(z), *value.shape[1:])).index_add(0, i, value)

        oh = (z[i] != z[j]).to(r.dtype)
        w = oh * switch(r, 1.05, 1.55)
        count = pool(w)
        m = self.modulation(
            torch.stack((z.to(r.dtype), count, count.square() * 0.25), -1)
        )
        depth, rate, shift = (0.5 * (m[i] + m[j])).tanh().unbind(1)
        d = 4.5 * (1 + 0.25 * depth)
        a = 2.2 * (1 + 0.25 * rate)
        r0 = 0.97 + 0.08 * shift
        e = torch.exp(-a * (r - r0))
        b = 1.0
        if self.kind != "morse":
            # Other contacts beyond the single H or double O coordination.
            excess = (count[i] - w - z[i]).relu().square()
            other = (count[j] - w - z[j]).relu().square()
            b = torch.rsqrt(
                1 + torch.nn.functional.softplus(self.penalty) * (excess + other)
            )
        # Directed edges are counted twice. Constant per oxygen sets the gauge.
        pair = (
            0.5 * (oh * switch(r, 1.2, 2.1) * d * (e.square() - 2 * b * e)).sum()
            + 9.0 * z.sum()
        )
        if self.kind != "angular":
            return pair
        # Sum w_j w_k (cos(theta_jk)-target)^2 for unordered H pairs at O.
        u = v / r[:, None]
        p = pool(w[:, None] * u)
        t = pool(w[:, None, None] * u[:, :, None] * u[:, None, :])
        c = cos(radians(104.5)) + 0.12 * self.bend[0].tanh()
        k = 2.0 * torch.exp(self.bend[1].tanh())
        terms = (
            t.square().sum((1, 2))
            - 2 * c * p.square().sum(1)
            + c.square() * count.square()
        )
        return (
            pair + 0.5 * k * ((terms - (1 - c).square() * pool(w.square())) * z).sum()
        )

    def forward(self, x, cell, z, edges, outer):
        terms = super().forward(x, cell, z, edges, outer)
        terms["bond"] = self.bonds(z, *distances(x, cell, edges))
        return terms


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = BondWater(state["bond_kind"])
    model.load_state_dict(state["weights"])
    return LatentCalculator(model.to(device).eval(), state["offset"])
