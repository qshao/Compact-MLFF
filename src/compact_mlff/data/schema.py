"""Canonical physical labels; unknown provenance stays explicit."""
from dataclasses import dataclass
import numpy as np
from ase import Atoms

@dataclass
class Record:
    id: str
    atoms: Atoms
    energy_eV: float
    forces_eV_per_A: np.ndarray
    group_id: str | None = None

    def validate(self):
        a = self.atoms
        if not self.id or len(a) == 0:
            raise ValueError('Missing ID/atoms')
        if set(a.numbers) != {1,8} or sum(a.numbers == 1) != 2*sum(a.numbers == 8):
            raise ValueError('Only stoichiometric H/O water supported')
        if not a.pbc.all() or abs(np.linalg.det(a.cell)) < 1e-8:
            raise ValueError('Fully periodic nondegenerate cell required')
        if np.asarray(self.forces_eV_per_A).shape != (len(a),3):
            raise ValueError('Invalid force shape')
        if not all(np.isfinite(x).all() for x in
                   [a.positions, a.cell.array, self.energy_eV, self.forces_eV_per_A]):
            raise ValueError('Non-finite physical values')
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        if d.min() < .35:
            raise ValueError('Severe atomic overlap (<0.35 Angstrom)')


def validate_provenance(metadata):
    required = ['source','reference_method','dispersion','energy_units','force_units',
                'length_units','total_charge_e','spin_assumption','license','dft_code']
    if any(key not in metadata for key in required):
        raise ValueError('Missing required provenance fields')
    for key in ['reference_method','dispersion','energy_units','force_units','length_units','total_charge_e']:
        if metadata[key] is None or str(metadata[key]).upper() == 'UNKNOWN':
            raise ValueError(f'Unverified mandatory provenance: {key}')
    if not isinstance(metadata['reference_method'],str):
        raise ValueError('Mixed reference methods are not supported')
    if metadata['total_charge_e'] != 0:
        raise ValueError('Only neutral periodic water supported')
    if (metadata['energy_units'], metadata['force_units'], metadata['length_units']) != ('eV','eV/angstrom','angstrom'):
        raise ValueError('Normalize explicitly before canonical ingestion')
