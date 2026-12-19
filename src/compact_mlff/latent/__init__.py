"""Optional latent dispersion experiment."""

import numpy as np
from ase.calculators.calculator import all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from ..study.calculator import StateCalculator
from .model import Config, LatentWater, graph

__all__ = ["LatentCalculator", "LatentWater", "Config", "graph"]


class LatentCalculator(StateCalculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, model, offset=0.0):
        super().__init__()
        self.model = model
        self.offset = offset

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        frame = graph(self.atoms, self.model.config, self.model.centers.device)
        e, f, s = self.model.predict(frame, stress="stress" in properties)
        result = dict(
            energy=float(e.detach()) + self.offset * len(self.atoms),
            forces=f.detach().cpu().numpy(),
        )
        if s is not None:
            result["stress"] = full_3x3_to_voigt_6_stress(s.detach().cpu().numpy())
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("Nonfinite latent prediction")
        self.results = result
