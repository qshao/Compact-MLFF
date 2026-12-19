"""Explicit backend label keys; total eV energies and eV/Angstrom forces."""
from pathlib import Path
import numpy as np
from ase.io import read, write
from .schema import Record

def write_records(path, records, gauge, backend):
    if backend not in {'mace','nep'}:
        raise ValueError('Unsupported backend')
    frames = []
    for r in records:
        r.validate()
        a = r.atoms.copy()
        a.calc = None
        a.info = {'config_id': r.id, 'energy': gauge.apply(r.energy_eV,len(a))}
        if r.group_id is not None:
            a.info['group_id'] = r.group_id
        a.arrays['force'] = np.array(r.forces_eV_per_A, copy=True)
        frames.append(a)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    write(path,frames,format='extxyz')

def read_records(path, gauge, backend):
    if backend not in {'mace','nep'}:
        raise ValueError('Unsupported backend')
    result=[]
    for a in read(path,index=':',format='extxyz'):
        energy = a.get_potential_energy()
        r=Record(a.info['config_id'],a,gauge.restore(energy,len(a)),
                 a.arrays['force'].copy(),a.info.get('group_id'))
        r.validate()
        result.append(r)
    return result
