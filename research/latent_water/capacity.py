"""Water capacity sweep with an optional smooth atom-wise mixture."""

from dataclasses import replace
from math import sqrt

import torch
from compact_mlff.latent import LatentCalculator
from torch import nn

from bonding import BondWater

# width, number of residual blocks. The mixture replaces one dense block.
CASES = {
    "xs": (16, 0),
    "s": (27, 1),
    "m": (45, 1),
    "moe": (45, 1),
    "l": (85, 1),
    "xl": (107, 2),
}


class Mixture(nn.Module):
    """Smooth gates avoid discontinuous force jumps at expert boundaries."""

    def __init__(self, width):
        super().__init__()
        self.router = nn.Sequential(nn.Linear(width + 3, 4), nn.Softmax(-1))
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 11), nn.SiLU(), nn.Linear(11, width))
            for _ in range(4)
        )

    def forward(self, h, latent):
        weights = self.router(torch.cat([h, latent], -1))
        updates = torch.stack([expert(h) for expert in self.experts], 1)
        return (weights.unsqueeze(-1) * updates).sum(1)


class CapacityWater(BondWater):
    def __init__(self, name):
        width, depth = CASES[name]
        super().__init__("angular")
        self.name = name
        if name == "xs":
            return
        self.config = replace(self.config, width=width, rank=2)
        self.encoder = nn.Sequential(nn.Linear(98, width), nn.SiLU())
        self.source = nn.Linear(width, 8, bias=False)
        self.filter = nn.Linear(16, 8, bias=False)
        self.message = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList(
            Mixture(width)
            if name == "moe"
            else nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
            )
            for _ in range(depth)
        )
        self.modulation = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 3))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.energy = nn.Linear(width, 1)
        self.charge = nn.Linear(width, 1)
        self.dispersion = nn.Linear(width, 2)
        self.double()

    def encode(self, z, i, j, v, r):
        if self.name == "xs":
            return super().encode(z, i, j, v, r)
        switch = (1 - (r / self.config.cutoff) ** 2) ** 3
        phi = torch.exp(-(((r[:, None] - self.centers) / 0.24) ** 2)) * switch[:, None]
        u = v / r[:, None]
        # Frobenius norm of the second moment with off-diagonals counted twice.
        xy = sqrt(2) * u * u.roll(1, dims=1)
        basis = torch.cat([torch.ones_like(r[:, None]), u, u.square(), xy], 1)
        edge = (phi[:, :, None] * basis[:, None, :]).flatten(1)
        pool = edge.new_zeros((2 * len(z), 160)).index_add(0, 2 * i + z[j], edge)
        moments = pool.view(len(z), 32, 10)
        scalar = moments[:, :, 0]
        vector = moments[:, :, 1:4].square().sum(-1)
        quad = moments[:, :, 4:].square().sum(-1) - scalar.square() / 3
        h = self.encoder(torch.cat([self.species[z], scalar, vector, quad], 1))
        msg = self.source(h)[j] * self.filter(phi)
        h = h + self.message(msg.new_zeros((len(z), 8)).index_add(0, i, msg))
        for block in self.blocks:
            if isinstance(block, Mixture):
                latent = torch.cat([self.charge(h).tanh(), self.dispersion(h)], 1)
                h = h + block(h, latent)
            else:
                h = h + block(h)
        return h, switch


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = CapacityWater(state["capacity"])
    model.load_state_dict(state["weights"])
    return LatentCalculator(model.to(device).eval(), state["offset"])
