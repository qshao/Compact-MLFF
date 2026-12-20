"""Linear-neighbor angular powers and continuous H/O chemical features."""

from itertools import combinations_with_replacement
from math import factorial, prod

import torch
from compact_mlff.latent import LatentCalculator
from torch import nn

from bonding import switch
from hybrid import HybridWater


class AngularPowers(nn.Module):
    """Squared symmetric tensor norms contracted to Legendre orders 3 and 4."""

    def __init__(self):
        super().__init__()
        # Every symmetric monomial is its prefix times one coordinate.
        previous = [()]
        factors = [1]
        for degree in range(1, 5):
            terms = list(combinations_with_replacement(range(3), degree))
            self.register_buffer(
                f"prefix{degree}", torch.tensor([previous.index(t[:-1]) for t in terms])
            )
            self.register_buffer(f"axis{degree}", torch.tensor([t[-1] for t in terms]))
            factors.extend(
                factorial(degree) // prod(factorial(t.count(k)) for k in range(3))
                for t in terms
            )
            previous = terms
        self.register_buffer("multiplicity", torch.tensor(factors, dtype=torch.float64))

    def forward(self, z, i, j, u, w):
        parts = [w[:, None], w[:, None] * u]
        for degree in (2, 3, 4):
            prefix = getattr(self, f"prefix{degree}")
            axis = getattr(self, f"axis{degree}")
            parts.append(parts[-1].index_select(1, prefix) * u.index_select(1, axis))
        moments = w.new_zeros((2 * len(z), 35)).index_add(
            0, 2 * i + z[j], torch.cat(parts, 1)
        )
        powers = moments.square() * self.multiplicity
        m0, m1, m2, m3, m4 = [t.sum(1) for t in powers.split((1, 3, 6, 10, 15), 1)]
        p3 = (5 * m3 - 3 * m1) / 2
        p4 = (35 * m4 - 30 * m2 + 3 * m0) / 8
        return torch.stack([p3, p4], 1).reshape(len(z), 4)


class LocalChemistry(nn.Module):
    """Symmetric soft bond order, local competition and latent polarization."""

    def forward(self, z, i, j, r, charge):
        def pool(a):
            return r.new_zeros((len(z), a.shape[1])).index_add(0, i, a)

        oh = (z[i] != z[j]).to(r.dtype)
        w = oh * switch(r, 1.1, 1.55)
        count = pool(w[:, None]).squeeze(1)
        valence = 1 + z.to(r.dtype)
        saturation = torch.rsqrt(1 + (count - valence).relu().square())
        order = w * saturation[i] * saturation[j]
        # Smooth contact band identifies possible H bonds, without assigning donors.
        contact = oh * (1 - switch(r, 1.15, 1.65)) * switch(r, 2.15, 2.65)
        dq = charge[j] - charge[i]
        hh = ((z[i] + z[j]) == 0).to(r.dtype) * switch(r, 0.9, 1.45)
        signals = pool(
            torch.stack(
                [
                    order,
                    order * (r - 0.97),
                    order * (count[j] - valence[j]),
                    w * (1 - w),
                    contact,
                    order * dq,
                    contact * dq,
                    hh,
                ],
                1,
            )
        )
        return torch.cat([(count - valence)[:, None], signals], 1)


class RichWater(HybridWater):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("angular3_4", "rich"):
            raise ValueError(kind)
        self.name = kind
        self.powers = AngularPowers()
        self.chem = LocalChemistry() if kind == "rich" else None
        self.extra = nn.Linear(
            13 if self.chem else 4, 85, bias=False, dtype=torch.float64
        )
        nn.init.zeros_(self.extra.weight)

    def encode(self, z, i, j, v, r):
        x, taper = super().encode(z, i, j, v, r)
        extra = self.powers(z, i, j, v / r[:, None], taper)
        if self.chem is not None:
            extra = torch.cat([extra, self.chem(z, i, j, r, x[:, 85])], 1)
        h = x[:, :85] + self.extra(extra.asinh())
        return torch.cat(
            [h, self.charge(h).tanh(), self.dispersion(h), x[:, 88:]], 1
        ), taper


def initialize(kind, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["capacity"] != "hybrid":
        raise ValueError("Expected hybrid baseline")
    model = HybridWater() if kind == "hybrid" else RichWater(kind)
    base = HybridWater()
    base.load_state_dict(state["weights"])
    model.load_state_dict({**model.state_dict(), **base.state_dict()})
    return model


def restore(path, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = (
        HybridWater() if state["capacity"] == "hybrid" else RichWater(state["capacity"])
    )
    model.load_state_dict(state["weights"])
    return LatentCalculator(model.to(device).eval(), state["offset"])
