"""Named Cheng water-source inspection and explicit atomic-unit normalization."""
import json
from pathlib import Path
import numpy as np
from ase.io import read
from .schema import Record, validate_provenance
from .split import sha256

# CODATA 2018 constants, fixed for reproducible conversion independent of ASE defaults.
BOHR_A = 0.529177210903
HARTREE_EV = 27.211386245988


def inspect_water(raw_dir):
    raw = Path(raw_dir)
    acquisition=json.loads((raw/'acquisition.json').read_text())
    for entry in acquisition['files']:
        if sha256(raw/Path(entry['file']).name) != entry['sha256']:
            raise ValueError('Raw source hash changed')
    cp2k=(raw/'input-files__cp2k-input__in.cp2k').read_text()
    for token in ['PARAMETRIZATION REVPBE','FRACTION 0.25','TYPE DFTD3',
                  'BASIS_SET TZV2P-GTH','POTENTIAL GTH-PBE-q6']:
        if token not in cp2k:
            raise ValueError(f'Unverified reference input: {token}')
    xyz=read(raw/'dataset_1593.xyz',index=':',format='extxyz')
    # Independently parse original n2p2 source and check every raw label.
    blocks=[]
    block=None
    for line in (raw/'training-set__input.data').read_text().splitlines():
        parts=line.split()
        if not parts: continue
        if parts[0]=='begin': block={'cell':[],'positions':[],'forces':[],'symbols':[]}
        elif parts[0]=='lattice': block['cell'].append(list(map(float,parts[1:4])))
        elif parts[0]=='atom':
            block['positions'].append(list(map(float,parts[1:4])))
            block['symbols'].append(parts[4])
            block['forces'].append(list(map(float,parts[-3:])))
        elif parts[0]=='energy': block['energy']=float(parts[1])
        elif parts[0]=='charge': block['charge']=float(parts[1])
        elif parts[0]=='end': blocks.append(block); block=None
    if len(xyz)!=1593 or len(blocks)!=1593:
        raise ValueError('Expected 1593 original configurations in both source formats')
    residual={'position':0.,'cell':0.,'energy':0.,'force':0.}
    records=[]
    for i,(a,b) in enumerate(zip(xyz,blocks)):
        if len(a)!=192 or b['charge']!=0 or a.get_chemical_symbols()!=b['symbols']:
            raise ValueError(f'Source composition/charge mismatch: {i}')
        values={'position':(a.positions,b['positions']), 'cell':(a.cell.array,b['cell']),
                'energy':(a.info['TotEnergy'],b['energy']), 'force':(a.arrays['force'],b['forces'])}
        for key,(left,right) in values.items():
            delta=float(np.max(np.abs(np.asarray(left)-np.asarray(right))))
            residual[key]=max(residual[key],delta)
            if delta>1e-7: raise ValueError(f'Source formats disagree: frame {i} {key}: {delta}')
        converted=a.copy()
        converted.set_cell(a.cell.array*BOHR_A,scale_atoms=False)
        converted.positions=a.positions*BOHR_A
        converted.info={}
        converted.arrays.pop('force',None)
        record=Record(f'ch water:{i:04d}'.replace(' ', '_'),converted,
                      a.info['TotEnergy']*HARTREE_EV,
                      a.arrays['force']*(HARTREE_EV/BOHR_A),None)
        records.append(record)
    metadata={'source':acquisition['repository'],'source_commit':acquisition['commit'],
              'reference_method':'revPBE0 (25% truncated exact exchange; source input)',
              'dispersion':'D3 (source CP2K input; no added simulation correction)',
              'dft_code':'CP2K; exact version UNKNOWN','basis':'TZV2P-GTH with ADMM cpFIT3',
              'pseudopotentials':'GTH-PBE-q1 H; GTH-PBE-q6 O',
              'spin_assumption':'UNKNOWN: no per-frame spin metadata provided',
              'total_charge_e':0,'energy_units':'eV','force_units':'eV/angstrom','length_units':'angstrom',
              'original_units':{'energy':'hartree','forces':'hartree/bohr','length':'bohr'},
              'conversion':{'bohr_to_angstrom':BOHR_A,'hartree_to_eV':HARTREE_EV},
              'unit_evidence':['https://docs.deepmodeling.com/projects/dpdata/en/latest/_modules/dpdata/plugins/n2p2.html',
                               'All labels match source n2p2 input.data in atomic units',
                               'Converted first cell ~12.42 Angstrom matches source CP2K cell'],
              'method_evidence':'Bundled CP2K input and source paper; no per-frame electronic logs',
              'license':'UNKNOWN; local research use; do not redistribute reference data',
              'groups':None,'state_points':None,'cross_format_max_abs_raw':residual,
              'restrictions':['Exploratory frame holdout only; grouping unavailable',
                              'No experimental property validation or transferability claim',
                              'Exact CP2K version and per-frame spin/convergence unknown']}
    validate_provenance(metadata)
    return records,metadata
