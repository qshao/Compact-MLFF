"""ASE cache keys for electronic state and dipole reference metadata."""

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


def dipole_origin(atoms):
    origin = np.asarray(atoms.info.get("dipole_origin_A", (0.0, 0.0, 0.0)), dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite dipole origin in Å")
    return origin


class StateCalculator(Calculator):
    """Include metadata ASE omits from its default structural cache key."""

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self.atoms is not None:
            for key in ("total_charge_e", "charge", "spin", "dipole_origin_A"):
                if not np.array_equal(self.atoms.info.get(key), atoms.info.get(key)):
                    changes.append(key)
            if atoms.constraints or self.atoms.constraints:
                changes.append("constraints")
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        # ASE copies the info mapping shallowly. An in-place edit must invalidate it.
        if "dipole_origin_A" in self.atoms.info:
            self.atoms.info["dipole_origin_A"] = dipole_origin(self.atoms).copy()
        if (
            not np.isfinite(self.atoms.positions).all()
            or not np.isfinite(self.atoms.cell.array).all()
        ):
            raise ValueError("Nonfinite geometry")
        q = self.atoms.info.get("total_charge_e", 0)
        if self.atoms.info.get("charge", q) != q:
            raise ValueError("Inconsistent total charge metadata")
