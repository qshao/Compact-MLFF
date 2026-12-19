"""Canonical physical evaluator results and content fingerprints."""
from dataclasses import dataclass, field
import hashlib
import json
from typing import Protocol
import numpy as np


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass
class PhysicsResult:
    energy_eV: float
    forces_eV_per_A: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    def validate(self, atoms):
        if self.forces_eV_per_A.shape != (len(atoms), 3):
            raise ValueError('Physics force shape/atom ordering mismatch')
        if not np.isfinite(self.energy_eV) or not np.isfinite(self.forces_eV_per_A).all():
            raise ValueError('Nonfinite physical energy/forces')
        return self


class PhysicsEvaluator(Protocol):
    def fingerprint(self) -> str: ...
    def provenance(self) -> dict: ...
    def evaluate(self, atoms) -> PhysicsResult: ...
