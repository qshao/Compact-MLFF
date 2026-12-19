"""Run one reference method per isolated job with evidence of GPU execution."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import yaml
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from compact_mlff.data.split import sha256
from compact_mlff.physics.base import content_hash
from compact_mlff.physics.cache import structure_hash
from compact_mlff.project import project_root
from compact_mlff.qualification.execution import configure_device
from compact_mlff.resources import gpu_session
from . import molecular, periodic

ENGINES = dict(qe=periodic.qe, pyscf=molecular.pyscf, xtb=molecular.xtb, lammps=periodic.lammps)
FIELDS = {'qe': {'image', 'executable', 'pseudopotentials', 'kpts', 'ecutwfc', 'ecutrho'},
          'lammps': {'executable', 'cutoff'},
          'pyscf': {'executable', 'cuda', 'charge', 'spin', 'basis', 'xc'},
          'xtb': {'executable', 'parameters', 'charge', 'spin'}}


def _recipe(engine, spec):
    optional = {'pyscf': {'grid_level', 'scf_tol'}, 'qe': {'conv_thr', 'gamma_only'}}
    if (engine not in ENGINES or not FIELDS[engine].issubset(spec)
            or set(spec) - FIELDS[engine] - optional.get(engine, set())):
        raise ValueError('Unknown engine or missing/unsupported settings')
    spec = deepcopy(spec)
    if engine in ('pyscf', 'qe'):
        key = 'scf_tol' if engine == 'pyscf' else 'conv_thr'
        value = spec.setdefault(key, 1e-10)
        if type(value) not in (int,float) or not 0 < value < 1:
            raise ValueError('Invalid SCF tolerance')
    if engine == 'pyscf':
        grid = spec.setdefault('grid_level', 3)
        if type(grid) is not int or not 0 <= grid <= 9:
            raise ValueError('Invalid molecular grid level')
    root = project_root()
    for key in ('executable', 'cuda', 'parameters'):
        if key in spec:
            spec[key] = str((root / spec[key]).absolute())
    if engine in ('pyscf', 'xtb'):
        if any(type(spec[k]) is not int for k in ('spin', 'charge')) or spec['spin'] < 0:
            raise ValueError('Expected integer charge and nonnegative spin (2S)')
    if engine == 'lammps':
        if type(spec['cutoff']) not in (float, int) or not 0 < spec['cutoff'] < np.inf:
            raise ValueError('Invalid LAMMPS cutoff')
    if engine == 'qe':
        gamma = spec.setdefault('gamma_only', False)
        if type(gamma) is not bool or (gamma and spec['kpts'] != [1,1,1]):
            raise ValueError('Gamma optimization requires a single Gamma point')
        if not re.fullmatch(r'nvcr\.io/nvidia/nvhpc@sha256:[0-9a-f]{64}', spec['image']):
            raise ValueError('A digest-pinned NVIDIA HPC SDK runtime is required')
        if len(spec['kpts']) != 3 or any(type(k) is not int or k < 1 for k in spec['kpts']):
            raise ValueError('Invalid k-point grid')
        if any(type(spec[k]) not in (int,float) for k in ('ecutwfc','ecutrho')):
            raise ValueError('Numeric plane wave cutoffs required')
        if not 0 < spec['ecutwfc'] <= spec['ecutrho'] < np.inf:
            raise ValueError('Invalid plane wave cutoffs')
        spec['pseudopotentials'] = {k: str((root / v).resolve())
                                    for k,v in spec['pseudopotentials'].items()}
    return spec


def export_frame(path, atoms, result, engine, fingerprint):
    """Drop stale labels and preserve atom order in a standalone ASE record."""
    frame = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
    frame.info.update(engine=engine, physics_sha256=fingerprint)
    frame.calc = SinglePointCalculator(frame, energy=result.energy_eV, forces=result.forces_eV_per_A)
    write(path, frame, format='extxyz')


class GPUReference:
    supported_properties = ('energy', 'forces')

    def __init__(self, engine, config, output, gpu=0):
        if isinstance(config, (str, Path)):
            config = yaml.safe_load(Path(config).read_text())
        self.engine = engine
        self.recipe = _recipe(engine, config[engine])
        self.output = Path(output).resolve()
        self.gpu = gpu

    def provenance(self):
        files = list(Path(__file__).parent.glob('*.py'))
        if 'executable' in self.recipe:
            files.append(Path(self.recipe['executable']))
        if self.engine == 'xtb':
            files.append(Path(self.recipe['parameters']) / 'param_gfn2-xtb.txt')
        if self.engine == 'qe':
            files.extend(map(Path, self.recipe['pseudopotentials'].values()))
        return dict(engine=self.engine, settings=deepcopy(self.recipe),
                    file_sha256={str(p): sha256(p) for p in files})

    def fingerprint(self):
        return content_hash(self.provenance())

    def validate(self, atoms):
        if (not len(atoms) or (atoms.numbers < 1).any() or not np.isfinite(atoms.positions).all()
                or not np.isfinite(atoms.cell.array).all() or atoms.constraints):
            raise ValueError('Expected finite, unconstrained input geometry')
        if self.engine in ('qe','lammps'):
            if not atoms.pbc.all() or np.linalg.det(atoms.cell.array) <= 0:
                raise ValueError('A right-handed 3D periodic cell is required')
        elif atoms.pbc.any():
            raise ValueError('An isolated molecule with no PBC is required')
        if self.engine == 'qe':
            if set(atoms.get_chemical_symbols()) - self.recipe['pseudopotentials'].keys():
                raise ValueError('Missing pseudopotential for input species')
        charge = self.recipe.get('charge', 0)
        spin = self.recipe.get('spin', 0)
        if atoms.info.get('total_charge_e', charge) != charge or (
                atoms.has('initial_charges') and not np.isclose(atoms.get_initial_charges().sum(), charge)):
            raise ValueError('Charge mismatch')
        if atoms.get_initial_magnetic_moments().any():
            raise ValueError('Set total spin in the recipe instead of atomic magnetic moments')
        electrons = int(atoms.numbers.sum()) - charge
        if electrons <= 0 or spin > electrons or (electrons - spin) % 2:
            raise ValueError('Incompatible electron count and spin')

    def evaluate(self, atoms):
        return self._execute(atoms, startup=False)

    def startup(self, atoms):
        if self.engine not in ('qe', 'pyscf'):
            raise ValueError('Initialization only is available for QE and PySCF')
        return self._execute(atoms, startup=True)

    def _execute(self, atoms, startup):
        self.validate(atoms)
        provenance = self.provenance()
        device = configure_device(self.gpu)
        self.output.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix=self.engine+'-', dir=self.output))
        info = dict(provenance=provenance, device=device, structure_sha256=structure_hash(atoms),
                    units=['eV', 'eV/angstrom'], application_validated=False)

        def run(command, **extra):
            env = {k:v for k,v in os.environ.items() if not k.startswith(('XTB','PYTHONPATH'))}
            env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', **extra)
            (path/'request.json').write_text(json.dumps(dict(info, command=command, overrides=extra), indent=2))
            with (path/'engine.log').open('w') as log:
                subprocess.run(command, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, check=True)
            return (path/'engine.log').read_text(errors='replace')

        try:
            with gpu_session():
                if startup:
                    info['startup'] = ENGINES[self.engine](atoms, path, self.recipe, run, startup=True)
                    target = path / 'startup_receipt.json'
                    target.write_text(json.dumps(info, indent=2))
                    return target
                result = ENGINES[self.engine](atoms, path, self.recipe, run).validate(atoms)
            if self.provenance() != provenance:
                raise ValueError('Reference implementation changed during evaluation')
            export_frame(path/'reference.extxyz', atoms, result, self.engine, content_hash(provenance))
            info.update(frame_sha256=sha256(path/'reference.extxyz'), energy_eV=result.energy_eV, forces_eV_per_A=result.forces_eV_per_A.tolist(),
                        diagnostics=result.diagnostics, log_sha256=sha256(path/'engine.log'))
            (path/'result.json').write_text(json.dumps(info, indent=2, allow_nan=False))
            result.diagnostics['directory'] = str(path)
            return result
        except Exception as error:
            (path/'failure.txt').write_text(str(error))
            raise RuntimeError(f'{self.engine} GPU evaluation failed in {path}: {error}') from error


class ReferenceCalculator(Calculator):
    """ASE bridge for single-point energy and unconstrained Cartesian forces."""
    implemented_properties = ['energy', 'forces']

    def __init__(self, evaluator):
        super().__init__()
        self.evaluator = evaluator

    def calculate(self, atoms=None, properties=('energy','forces'), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        result = self.evaluator.evaluate(self.atoms)
        self.results = dict(energy=result.energy_eV, forces=result.forces_eV_per_A)
