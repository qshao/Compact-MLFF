"""Composable energy terms sharing the MS2 periodic graph and linear basis."""

from dataclasses import dataclass

import torch
from ion_model import Ionic, smooth


@dataclass(frozen=True)
class Contact:
    pair: tuple[str, str]
    amplitude: float
    decay: float
    onset: float
    cutoff: float

    def __post_init__(self):
        import math

        if not (
            len(self.pair) == 2
            and 0 < self.onset < self.cutoff
            and self.amplitude > 0
            and self.decay > 0
            and all(map(math.isfinite, (self.amplitude, self.decay, self.cutoff)))
        ):
            raise ValueError("Invalid contact prior")

    def energy(self, r, z, i, j, species):
        a, b = (species.symbols.index(s) for s in self.pair)
        mask = ((z[i] == a) & (z[j] == b)) | ((z[j] == a) & (z[i] == b))
        return (
            0.5
            * self.amplitude
            * (
                mask
                * torch.exp(self.decay * (self.onset - r))
                * smooth(r, self.onset, self.cutoff)
            ).sum()
        )


@dataclass(frozen=True)
class Modules:
    angular: bool = True
    contact: Contact | None = None
    electrostatics: str = "local"

    def __post_init__(self):
        if self.electrostatics not in ("local", "formal", "adaptive"):
            raise ValueError("Unsupported electrostatics")

    def size(self, m):
        return m.width if self.angular else m.pairs.shape[1] * len(m.centers)


class Hybrid(Ionic):
    def __init__(self, modules, fit, **kwargs):
        super().__init__(**kwargs)
        self.modules_config = modules
        self.mode = modules.electrostatics
        k = modules.size(self)
        if (
            fit["arm"] != self.mode
            or len(fit["weights"]) != k
            or (self.mode != "adaptive" and fit["response"] != 0)
        ):
            raise ValueError("Incompatible fit")
        if modules.contact and modules.contact.cutoff > self.cutoff:
            raise ValueError("Graph too short")
        self.coeff[:k].copy_(torch.tensor(fit["weights"], dtype=self.coeff.dtype))
        self.offset = fit["offset"]
        self.response = fit["response"]

    def terms(self, x, c, z, i, j, s):
        features, core, dq, r = self.local(x, c, z, i, j, s)
        k = self.modules_config.size(self)
        terms = {"core": core, "local": features[:k] @ self.coeff[:k]}
        prior = self.modules_config.contact
        if prior:
            terms["contact"] = prior.energy(r, z, i, j, self.species)
        if self.mode != "local":
            q = self.formal[z] + self.response * dq
            terms["electrostatics"] = self.electro(x, c, z, i, j, r, q)
        return terms

    def forward(self, *g):
        return sum(self.terms(*g).values())
