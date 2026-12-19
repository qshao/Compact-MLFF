"""Reversible per-atom offset for fixed-composition water, fit on train only."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class EnergyGauge:
    offset_eV_per_atom: float
    fitted_ids: tuple[str, ...]

    @classmethod
    def fit(cls, records, allowed_ids=None):
        if not records or (allowed_ids is not None and any(r.id not in allowed_ids for r in records)):
            raise ValueError('Offset fitting requires nonempty authorized training records')
        offset = float(np.mean([r.energy_eV/len(r.atoms) for r in records]))
        if not np.isfinite(offset):
            raise ValueError('Nonfinite energy offset')
        return cls(offset, tuple(r.id for r in records))

    def apply(self, energy, n):
        return energy - n*self.offset_eV_per_atom

    def restore(self, energy, n):
        return energy + n*self.offset_eV_per_atom
