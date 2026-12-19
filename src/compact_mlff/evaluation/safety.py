"""Engineering crash guards; these thresholds do not certify physical accuracy."""
from io import StringIO
from pathlib import Path
import numpy as np
from ase.io import read


def minimum_distance(atoms):
    """Exact nearest pair via a short neighbor search, with a general fallback."""
    try:
        from matscipy.neighbours import neighbour_list
    except ImportError:
        from ase.neighborlist import neighbor_list as neighbour_list
    distances=neighbour_list('d',atoms,cutoff=2.0)
    if len(distances):
        return float(np.min(distances))
    distances=atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances,np.inf)
    return float(np.min(distances))


def complete_tail(path,limit=65536):
    path=Path(path)
    if not path.exists(): return []
    with path.open('rb') as handle:
        handle.seek(0,2);size=handle.tell();offset=max(0,size-limit)
        handle.seek(offset);payload=handle.read()
    lines=payload.decode('ascii').splitlines(keepends=True)
    if offset and lines: lines=lines[1:]
    if lines and not lines[-1].endswith('\n'): lines=lines[:-1]
    return lines


def latest_xyz(path,natoms):
    lines=complete_tail(path,max(65536,natoms*1024))
    for index in range(len(lines)-1,-1,-1):
        if lines[index].strip()==str(natoms) and index+natoms+2<=len(lines):
            return read(StringIO(''.join(lines[index:index+natoms+2])),format='extxyz')
    return None


def forces_of(atoms):
    forces=atoms.arrays.get('force')
    if forces is None and atoms.calc is not None:
        forces=atoms.calc.results.get('forces')
    if forces is None or np.asarray(forces).shape!=(len(atoms),3):
        raise RuntimeError('MD output is missing atomic force evidence')
    return np.asarray(forces)


def inspect_state(atoms,force_limit=1000.,overlap_A=.35):
    if not np.isfinite(atoms.positions).all(): raise RuntimeError('Nonfinite MD positions')
    forces=forces_of(atoms)
    if not np.isfinite(forces).all(): raise RuntimeError('Nonfinite MD forces')
    if 'vel' in atoms.arrays and not np.isfinite(atoms.arrays['vel']).all():
        raise RuntimeError('Nonfinite MD velocities')
    maximum=float(np.linalg.norm(forces,axis=1).max())
    if maximum>force_limit: raise RuntimeError(f'Diverging MD force: {maximum} > {force_limit} eV/A')
    distance=minimum_distance(atoms)
    if distance<overlap_A: raise RuntimeError(f'Severe MD atomic overlap: {distance} A')
    return distance,maximum


class NativeMDHealth:
    """Inspect completed native output while GPUMD runs, then again at exit.

    Partial trailing writes are ignored until complete. Crash limits are
    explicit, configurable engineering bounds, not scientific acceptance.
    """
    def __init__(self,natoms,force_limit=1000.,energy_change_limit=10.,require_neutrality=False):
        if (not np.isfinite([natoms,force_limit,energy_change_limit]).all()
            or natoms<=0 or force_limit<=0 or energy_change_limit<=0):
            raise ValueError('Positive MD health parameters required')
        self.natoms=natoms;self.force_limit=force_limit
        self.require_neutrality=require_neutrality
        self.energy_change_limit=energy_change_limit
        self.initial_total=None;self.checks=0;self.frames_checked=0
        self._last_xyz_signature=None

    def __call__(self,directory):
        directory=Path(directory);self.checks+=1
        thermo=directory/'thermo.out'
        lines=[line for line in complete_tail(thermo) if line.strip() and not line.lstrip().startswith('#')]
        if lines:
            values=np.fromstring(lines[-1],sep=' ')
            if len(values)<3 or not np.isfinite(values).all():
                raise RuntimeError('Nonfinite or malformed native MD thermodynamics')
            if self.initial_total is None:
                with thermo.open() as handle:
                    for line in handle:
                        if line.strip() and not line.lstrip().startswith('#'):
                            first=np.fromstring(line,sep=' ')
                            if len(first)<3 or not np.isfinite(first).all():
                                raise RuntimeError('Invalid initial native MD energy')
                            self.initial_total=float(first[1]+first[2]);break
            excursion=abs(float(values[1]+values[2])-self.initial_total)/self.natoms
            if excursion>self.energy_change_limit:
                raise RuntimeError(f'Diverging total MD energy: {excursion} eV/atom')
        xyz=directory/'trajectory.xyz'
        if xyz.exists():
            stat=xyz.stat();signature=(stat.st_size,stat.st_mtime_ns)
            if signature!=self._last_xyz_signature:
                atoms=latest_xyz(xyz,self.natoms)
                if atoms is not None:
                    inspect_state(atoms,self.force_limit)
                    if self.require_neutrality:neutrality_of(atoms)
                    self.frames_checked+=1
                self._last_xyz_signature=signature

    def report(self):
        return {'runtime_checks':self.checks,'runtime_frames_checked':self.frames_checked,
                'maximum_force_eV_per_A':self.force_limit,
                'maximum_energy_excursion_eV_per_atom':self.energy_change_limit,
                'minimum_allowed_distance_A':.35,
                'meaning':'Engineering crash guards; not physical-property acceptance thresholds'}


def neutrality_of(atoms,required=True):
    """Measure learned-charge neutrality; no atomic-charge reference is invented."""
    charges=None
    if atoms.calc is not None:charges=atoms.calc.results.get('charges')
    if charges is None:charges=atoms.arrays.get('charge',atoms.arrays.get('charges'))
    if charges is None:
        if required:raise RuntimeError('Native long-range output is missing charge evidence')
        return None
    charges=np.asarray(charges)
    if charges.shape!=(len(atoms),) or not np.isfinite(charges).all():
        raise RuntimeError('Invalid learned charges')
    residual=abs(float(np.sum(charges,dtype=np.float64)))
    tolerance=max(1e-6,32*np.finfo(np.float32).eps*float(np.sum(abs(charges))))
    if residual>tolerance:raise RuntimeError(f'Native model is not neutral: {residual} e > {tolerance} e')
    return {'total_charge_e':float(np.sum(charges,dtype=np.float64)),
            'absolute_residual_e':residual,'tolerance_e':tolerance,
            'tolerance_basis':'float32 accumulation bound based on sum of absolute learned charges'}
