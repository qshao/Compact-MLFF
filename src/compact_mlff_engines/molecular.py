"""Isolated molecular GPU workers. ASE uses eV and Å, both engines return gradients."""
import json
import re
from pathlib import Path

import numpy as np
from ase import units
from ase.io import write

from compact_mlff.physics.base import PhysicsResult


def from_gradient(energy, gradient, details):
    return PhysicsResult(float(energy) * units.Hartree,
                         -np.asarray(gradient, float) * (units.Hartree / units.Bohr), details)


def xtb(atoms, path, recipe, run):
    write(path / 'input.xyz', atoms, format='xyz')
    log = run([recipe['executable'], 'input.xyz', '--gfn', '2', '--grad', '--norestart',
               '--chrg', str(recipe['charge']), '--uhf', str(recipe['spin'])],
              XTB_GPU_SCC='1', XTBGPU_VERBOSE='1', XTB_SCC_FP32='0',
              XTBPATH=recipe['parameters'], XTBHOME=recipe['parameters'])
    gpu = re.search(r'\[xtbgpu-scc\].*iters=([1-9]\d*) \(fp32 0,', log)
    if (not gpu or 'using the CPU path' in log or 'normal termination of xtb' not in log
            or 'convergence criteria satisfied' not in log):
        raise ValueError('Missing converged GPU xTB SCC evidence')
    rows = (path / 'gradient').read_text().splitlines()
    n = len(atoms)
    if (len(rows) != 2*n+3 or rows[0].strip() != '$grad' or rows[-1].strip() != '$end'
            or [r.split()[-1].capitalize() for r in rows[2:2+n]] != atoms.get_chemical_symbols()):
        raise ValueError('Unexpected xTB gradient layout or atom order')
    energy = re.search(r'SCF energy\s*=\s*(\S+)', rows[1]).group(1)
    gradients = [r.replace('D', 'E').split() for r in rows[2+n:-1]]
    return from_gradient(energy, gradients, {'gpu_scc_iterations': int(gpu[1])})


def pyscf(atoms, path, recipe, run, startup=False):
    payload = dict(startup=startup, grid_level=recipe.get('grid_level', 3),
                   scf_tol=recipe.get('scf_tol', 1e-10), atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())),
                   **{k: recipe[k] for k in ('charge', 'spin', 'basis', 'xc')})
    (path / 'molecule.json').write_text(json.dumps(payload))
    worker = Path(__file__).with_name('pyscf_worker.py')
    run([recipe['executable'], '-I', str(worker.resolve())],
        CUDA_PATH=recipe['cuda'], LD_LIBRARY_PATH=recipe['cuda'] + '/lib64',
        CUPY_CACHE_DIR=str(path / 'cupy'))
    if startup:
        return json.loads((path / 'startup.json').read_text())
    result = json.loads((path / 'gradient.json').read_text())
    if not result['converged'] or not result['gpu_density'] or result['device'] != 0:
        raise ValueError('GPU4PySCF convergence or device verification failed')
    return from_gradient(result.pop('energy'), result.pop('gradient'), result)
