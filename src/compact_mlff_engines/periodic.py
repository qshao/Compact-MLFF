"""Fixed-cell periodic GPU single points for Quantum ESPRESSO and LAMMPS."""
import os
import re
import shutil

import numpy as np
from ase import units
from ase.io import read, write

from compact_mlff.physics.base import PhysicsResult
from compact_mlff.physics.water import infer_molecules


def prepare_qe(atoms, path, recipe, startup=False):
    pseudo = {}
    for symbol in sorted(set(atoms.get_chemical_symbols())):
        dest = symbol + '.UPF'
        shutil.copyfile(recipe['pseudopotentials'][symbol], path / dest)
        header = (path / dest).read_text()
        if not re.search(r'<PP_HEADER\b[^>]*\belement="\s*' + symbol + r'\s*"', header):
            raise ValueError('QE pseudopotential element mismatch')
        if not re.search(r'functional="\s*SLA\s+PW\s+PBX\s+PBC\s*"', header):
            raise ValueError('This profile requires PBE pseudopotentials')
        pseudo[symbol] = dest
    settings = dict(control=dict(calculation='scf', tprnfor=True, pseudo_dir='./', outdir='./scratch'),
                    system=dict(ecutwfc=recipe['ecutwfc'], ecutrho=recipe['ecutrho'],
                                occupations='fixed', input_dft='PBE'),
                    electrons=dict(conv_thr=recipe.get('conv_thr', 1e-10)))
    if startup:
        settings['control']['nstep'] = 0
    write(path / 'pw.in', atoms, format='espresso-in', input_data=settings,
          pseudopotentials=pseudo, kpts=None if recipe.get('gamma_only') else tuple(recipe['kpts']))


def qe(atoms, path, recipe, run, startup=False):
    prepare_qe(atoms, path, recipe, startup)
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    log = run(['docker', 'run', '--rm', '--pull=never', '--network=none',
               '--gpus', 'device=' + uuid, '--user', f'{os.getuid()}:{os.getgid()}',
               '-e', 'OMP_NUM_THREADS=2', '-e', 'HOME=/tmp', '-w', '/work',
               '--mount', f'type=bind,source={path},target=/work',
               '--mount', f"type=bind,source={recipe['executable']},target=/opt/pw.x,readonly",
               '--entrypoint', '/opt/pw.x', recipe['image'], '-in', 'pw.in'])
    if not re.search(r'Program PWSCF v\.7\.6\s', log):
        raise ValueError('Expected Quantum ESPRESSO 7.6')
    if (not re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPU', log)
            or (not startup and 'convergence has been achieved' not in log) or 'JOB DONE.' not in log
            or 'convergence NOT achieved' in log):
        raise ValueError('QE did not confirm converged single-GPU execution')
    if startup:
        if 'iteration #' in log or '!    total energy' in log:
            raise ValueError('Unexpected SCF calculation during initialization')
        return {'version': '7.6', 'gpu_count': 1, 'nstep': 0}
    frame = read(path / 'engine.log', format='espresso-out')
    if not np.array_equal(frame.numbers, atoms.numbers):
        raise ValueError('Unexpected QE atom order')
    return PhysicsResult(frame.get_potential_energy(), frame.get_forces(),
                         {'version': '7.6', 'gpu_count': 1, 'scf_converged': True})


def prepare_lammps(atoms, path, recipe):
    """Flexible three-site water. Assign topology once per single point."""
    mols = infer_molecules(atoms)
    lengths = atoms.cell.diagonal()
    if (not atoms.cell.orthorhombic or min(lengths) <= 2*recipe['cutoff']):
        raise ValueError('LAMMPS requires an orthorhombic box longer than twice the cutoff')
    n = len(mols)
    lines = ['Compact-MLFF flexible water', '', f'{3*n} atoms', f'{2*n} bonds', f'{n} angles',
             '2 atom types', '1 bond types', '1 angle types', '']
    lines += [f'0 {length} {a}lo {a}hi' for length, a in zip(lengths, 'xyz')]
    lines += ['', 'Masses', '', '1 15.9994', '2 1.008', '', 'Atoms # full', '']
    coords = atoms.get_positions(wrap=True)
    bonds, angles = [], []
    for m, (o, h1, h2) in enumerate(mols, 1):
        for i in (o, h1, h2):
            xyz = ' '.join(map(str, coords[i]))
            lines.append(f'{i+1} {m} {1 if i==o else 2} {-0.834 if i==o else 0.417} {xyz}')
        for h in (h1, h2):
            bonds.append(f'{len(bonds)+1} 1 {o+1} {h+1}')
        angles.append(f'{m} 1 {h1+1} {o+1} {h2+1}')
    lines += ['', 'Bonds', '', *bonds, '', 'Angles', '', *angles, '']
    (path / 'water.data').write_text('\n'.join(lines))
    (path / 'in.water').write_text(f"""units real
atom_style full
boundary p p p
package gpu 1 neigh no split 1.0
read_data water.data
bond_style harmonic
bond_coeff 1 450.0 0.9572
angle_style harmonic
angle_coeff 1 55.0 104.52
special_bonds lj/coul 0.0 0.0 0.0
pair_style lj/cut/coul/long/gpu {recipe['cutoff']}
pair_coeff 1 1 0.1521 3.1507
pair_coeff 1 2 0 1
pair_coeff 2 2 0 1
kspace_style pppm/gpu 1.0e-7
thermo_style custom step pe
run 0
print "MLFF_PE $(pe:%.17g)"
write_dump all custom forces.dump id fx fy fz modify sort id format float %.17g
""")


def lammps(atoms, path, recipe, run):
    prepare_lammps(atoms, path, recipe)
    log = run([recipe['executable'], '-in', 'in.water'])
    if ('Device 0: NVIDIA' not in log or 'Using acceleration for lj/cut/coul/long:' not in log
            or 'Using acceleration for pppm:' not in log
            or not re.search(r'Average split:\s+1\.0000', log)):
        raise ValueError('LAMMPS CUDA pair acceleration not confirmed')
    energy = float(re.search(r'^MLFF_PE (\S+)$', log, re.M)[1])
    lines = (path / 'forces.dump').read_text().splitlines()
    data = np.loadtxt(lines[lines.index('ITEM: ATOMS id fx fy fz')+1:], ndmin=2)
    if not np.array_equal(data[:, 0], np.arange(1, len(atoms)+1)):
        raise ValueError('Unexpected LAMMPS atom IDs')
    factor = units.kcal / units.mol
    return PhysicsResult(energy * factor, data[:, 1:] * factor,
                         {'gpu_pair_style': 'lj/cut/coul/long/gpu', 'pppm': 'pppm/gpu'})
