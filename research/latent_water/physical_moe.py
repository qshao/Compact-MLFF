"""Continuous local-energy experts with geometry-defined water regimes."""

import torch
from compact_mlff.latent import LatentCalculator
from torch import nn

from bonding import switch
from capacity import CapacityWater

REGIMES = ("ordinary", "distorted", "coordination", "contact")


class WaterRegimes(nn.Module):
    """Local invariant scores. All distances are in Å, all signals dimensionless."""

    def forward(self, z, i, j, r):
        oh = z[i] != z[j]
        w = oh * switch(r, 1.10, 1.55)
        deformation = w * ((r - 0.97) / 0.16).square()
        close = torch.where(
            oh,
            switch(r, 0.67, 0.85),
            torch.where(z[i] == 1, switch(r, 2.20, 2.60), switch(r, 1.05, 1.40)),
        )
        features = torch.stack([w, w.square(), deformation, close], 1)
        count, squares, strain, contact = (
            r.new_zeros((len(z), 4)).index_add(0, i, features).unbind(1)
        )
        expected = 1.0 + z.to(r.dtype)
        # Count two simultaneous O contacts even if their fractional weights sum to one.
        competition = (1.0 - z) * (count.square() - squares)
        defect = (count - expected).square() + competition
        return torch.stack([count / expected, strain / expected, defect, contact], 1)


class PhysicalRouter(nn.Module):
    def forward(self, descriptors):
        _, strain, defect, contact = descriptors.unbind(1)
        scores = torch.stack(
            [
                torch.ones_like(strain),
                3 * strain / (1 + strain),
                6 * defect,
                6 * contact,
            ],
            1,
        )
        return scores / scores.sum(1, keepdim=True)


class SharedHead(nn.Sequential):
    def forward(self, x):
        return super().forward(x[:, :45])


class ExpertEnergy(nn.Module):
    def __init__(self, baseline, uniform):
        super().__init__()
        self.baseline = baseline
        self.uniform = uniform
        self.router = PhysicalRouter()
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(52, 20), nn.SiLU(), nn.Linear(20, 1))
            for _ in REGIMES
        )

    def forward(self, x):
        weights = self.router(x[:, -4:])
        if self.uniform:
            weights = torch.full_like(weights, 0.25)
        corrections = torch.cat([expert(x) for expert in self.experts], 1)
        return self.baseline(x[:, :45]) + (weights * corrections).sum(1, keepdim=True)


class PhysicalWater(CapacityWater):
    """Route only local residual energy. Keep bond and PME physics outside the gate."""

    def __init__(self, name="physical"):
        if name not in ("physical", "uniform"):
            raise ValueError(name)
        super().__init__("m")
        self.name = name
        self.blocks = nn.ModuleList()
        self.regimes = WaterRegimes()
        self.charge = SharedHead(self.charge)
        self.dispersion = SharedHead(self.dispersion)
        self.energy = ExpertEnergy(self.energy, name == "uniform")
        self.double()

    def encode(self, z, i, j, v, r):
        h, taper = super().encode(z, i, j, v, r)
        local = self.regimes(z, i, j, r)
        return torch.cat(
            [h, self.charge(h).tanh(), self.dispersion(h), local], 1
        ), taper


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    m = PhysicalWater(state["capacity"])
    m.load_state_dict(state["weights"])
    return LatentCalculator(m.to(device).eval(), state["offset"])
