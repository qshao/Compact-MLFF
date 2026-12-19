"""Explicit conversions. ASE stress is tension-positive; virial = -V * stress."""
import numpy as np

_FACTORS = {('eV','eV'): 1., ('angstrom','angstrom'): 1.,
            ('eV/angstrom','eV/angstrom'): 1., ('hartree','eV'): 27.211386245988,
            ('hartree/bohr','eV/angstrom'): 51.4220674763,
            ('GPa','eV/angstrom^3'): 1/160.2176634}

def convert(value, source, target):
    try:
        return np.asarray(value) * _FACTORS[source, target]
    except KeyError as exc:
        raise ValueError(f'Unsupported unit conversion: {source} -> {target}') from exc

def stress_to_virial(stress_voigt, volume):
    s = np.asarray(stress_voigt, dtype=float)
    if s.shape != (6,) or not np.isfinite(s).all() or volume <= 0:
        raise ValueError('Invalid ASE stress/volume')
    xx, yy, zz, yz, xz, xy = s
    return -volume * np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
