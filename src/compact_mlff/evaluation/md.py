"""Documented real MD adapters: ASE/CUDA-MACE and native GPUMD.

Seeded velocities, no thermostat, and total (potential+kinetic) drift.
"""
import csv
import json
from pathlib import Path
import time
import numpy as np
from ase import units
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import Stationary
from .velocities import thermalize_momenta
from ase.md.verlet import VelocityVerlet
from .md_stability import energy_trace
from .rdf import radial_distribution
from .throughput import neighbor_policy
from .safety import minimum_distance, inspect_state, NativeMDHealth, neutrality_of
from compact_mlff.data.split import sha256
from compact_mlff.resources import gpu_serialized


def initialize(atoms,temperature,seed):
    atoms=atoms.copy()
    thermalize_momenta(atoms,temperature_K=temperature,rng=np.random.default_rng(seed))
    Stationary(atoms)
    return atoms


def summarize_md(time_fs,potential,kinetic,natoms):
    t, total = energy_trace(time_fs, potential, kinetic, natoms)
    slope=float(np.polyfit(t,total,1)[0]/natoms)
    return {'drift_eV_per_atom_per_ps':slope,
            'max_total_energy_excursion_eV_per_atom':float(np.max(abs(total-total[0]))/natoms),
            'samples':len(t),'simulated_time_ps':float(t[-1]-t[0])}


@gpu_serialized
def run_mace_md(artifact,system,protocol,directory):
    if artifact.metadata.get('residual'):
        raise ValueError('Residual student alone is not a total MD potential; compose its physics first')
    import torch
    from mace.calculators import MACECalculator
    out=Path(directory); out.mkdir(parents=True,exist_ok=False)
    atoms=initialize(system,protocol['temperature_K'],protocol['seed'])
    atoms.calc=MACECalculator(model_paths=str(artifact.model_path),device='cuda',default_dtype='float64')
    from compact_mlff.backends.les import assert_model_architecture
    assert_model_architecture(atoms.calc.models[0],artifact.metadata['config'])
    assert next(atoms.calc.models[0].parameters()).device.type=='cuda'
    n=int(protocol['nve_steps']); dt=float(protocol['timestep_fs'])
    integrator=VelocityVerlet(atoms,dt*units.fs)
    rows=[]; frames=[]; minimum=np.inf; maxforce=0.
    force_limit=float(protocol.get('maximum_force_eV_per_A',1000.))
    energy_limit=float(protocol.get('maximum_energy_excursion_eV_per_atom',10.))
    initial_total=None
    torch.cuda.synchronize(); start=time.perf_counter()
    with Trajectory(out/'trajectory.traj','w',atoms) as trajectory:
        def observe():
            nonlocal minimum,maxforce,initial_total
            e=atoms.get_potential_energy(); ke=atoms.get_kinetic_energy(); f=atoms.get_forces()
            if not np.isfinite([e,ke]).all() or not np.isfinite(f).all() or not np.isfinite(atoms.positions).all():
                raise RuntimeError('Nonfinite MD state')
            maxforce=max(maxforce,float(np.linalg.norm(f,axis=1).max()))
            # Exact short neighbor search avoids a dense pair-distance matrix.
            minimum=min(minimum,minimum_distance(atoms))
            if maxforce>force_limit: raise RuntimeError('Diverging MD force')
            if initial_total is None: initial_total=e+ke
            if abs(e+ke-initial_total)/len(atoms)>energy_limit:
                raise RuntimeError('Diverging total MD energy')
            if minimum<.35: raise RuntimeError('Severe atomic overlap during MD')
            step=integrator.nsteps
            rows.append([step,step*dt,e,ke])
            trajectory.write()
            if step%10==0: frames.append(atoms.copy())
        integrator.attach(observe,interval=1)
        integrator.run(n)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    with open(out/'energies.csv','w') as f:
        writer=csv.writer(f); writer.writerow(['step','time_fs','potential_eV_shifted','kinetic_eV']);writer.writerows(rows)
    rows=np.asarray(rows)
    result=summarize_md(rows[:,1],rows[:,2],rows[:,3],len(atoms))
    result.update(status='PASS',atom_count=len(system),model_sha256=sha256(artifact.model_path),backend='mace',engine='ASE VelocityVerlet with CUDA forces',
                  model_family=artifact.metadata.get('model_family','mace'),
                  physics=artifact.metadata.get('long_range',{}).get('physics','local model; no added corrections'),
                  elapsed_s=elapsed,steps_per_s=n/elapsed,atom_steps_per_s=n*len(atoms)/elapsed,
                  gpu_force_inference=True,gpu_device=torch.cuda.get_device_name(0),
                  minimum_distance_A=minimum,max_force_eV_per_A=maxforce,
                  timestep_fs=dt,thermostat=None,equilibration_steps=0,
                  trajectory_stride=1,rdf_stride=10,
                  neighbor_policy=neighbor_policy(system,artifact.backend,artifact.metadata['config']['cutoff_A']),
                  crash_guards={'force_eV_per_A':force_limit,'energy_excursion_eV_per_atom':energy_limit},
                  energy_gauge='shifted; constant offset has no effect on forces or drift',
                  timing_scope='full MD including every-step safety and trajectory I/O')
    (out/'md_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (out/'md_report.json').write_text(json.dumps(result,indent=2)+'\n')
    rdf=radial_distribution(frames)
    rdf.update(equilibration_steps=0,sampling_interval_fs=dt*10,first_sample_step=0,
               simulated_time_ps=n*dt/1000,physical_validation=False)
    (out/'rdf_smoke.json').write_text(json.dumps(rdf,indent=2)+'\n')
    return result


def prepare_nep_md(artifact,system,protocol,directory):
    from calorine.gpumd import write_xyz
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    atoms=initialize(system,protocol['temperature_K'],protocol['seed'])
    write_xyz(out/'model.xyz',atoms)
    commands=[f'potential {artifact.model_path}']
    if artifact.backend=='qnep': commands+=['kspace ewald']
    commands += ['ensemble nve',f'time_step {protocol["timestep_fs"]}',
                 'dump_thermo 1',
                 'dump_xyz 1 trajectory.xyz precision double velocity force'+(' charge' if artifact.backend=='qnep' else ''),
                 f'run {protocol["nve_steps"]}']
    (out/'run.in').write_text('\n'.join(commands)+'\n')
    (out/'md_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    return out


@gpu_serialized
def run_nep_md(artifact,system,protocol,directory):
    from compact_mlff.resources import run_logged
    from compact_mlff.backends.nep import GPUMD
    out=prepare_nep_md(artifact,system,protocol,directory)
    health=NativeMDHealth(len(system),float(protocol.get('maximum_force_eV_per_A',1000.)),
                          float(protocol.get('maximum_energy_excursion_eV_per_atom',10.)),
                          require_neutrality=artifact.backend=='qnep')
    record=run_logged([str(GPUMD)],out/'execution',cwd=out,gpu=True,
                      health_check=health,poll_interval_seconds=.1)
    data=np.loadtxt(out/'thermo.out',ndmin=2)
    if not np.isfinite(data).all(): raise RuntimeError('Nonfinite native MD output')
    result=summarize_md(np.arange(1,len(data)+1)*protocol['timestep_fs'],data[:,2],data[:,1],len(system))
    frames=read(out/'trajectory.xyz',index=':',format='extxyz')
    minimum=np.inf;maxforce=0.;neutrality=[]
    for atoms in frames:
        distance,maximum=inspect_state(atoms,health.force_limit)
        minimum=min(minimum,distance);maxforce=max(maxforce,maximum)
        if artifact.backend=='qnep':neutrality.append(neutrality_of(atoms))
    if len(data)!=int(protocol['nve_steps']) or len(frames)!=int(protocol['nve_steps']):
        raise RuntimeError('Incomplete native MD energy/trajectory output')
    import re
    stdout=(out/'execution/stdout.log').read_text()
    durations=re.findall(r'Time used for this run = ([0-9.eE+-]+) second',stdout)
    if len(durations)!=1: raise RuntimeError('Unverified native timing format')
    duration=float(durations[0]);steps=int(protocol['nve_steps'])
    if 'number of GPUs = 1' not in stdout:
        raise RuntimeError('Native MD did not confirm one GPU')
    device=re.search(r'Device name:\s+([^\n]+)',stdout)
    if device is None: raise RuntimeError('Native GPU model not reported')
    result.update(status='PASS',atom_count=len(system),model_sha256=sha256(artifact.model_path),backend=artifact.backend,engine='native GPUMD',
                  native_integrator_wall_s=duration,steps_per_s=steps/duration,
                  native_process_wall_s=record['elapsed_s'],
                  native_process_steps_per_s=steps/record['elapsed_s'],
                  gpu_force_inference=True,gpu_device=device.group(1).strip(),
                  atom_steps_per_s=steps*len(system)/duration,
                  minimum_distance_A=minimum,max_sampled_force_eV_per_A=maxforce,
                  timestep_fs=protocol['timestep_fs'],thermostat=None,equilibration_steps=0,
                  timing_scope='native GPUMD integration loop including configured output; excludes process startup, initial force evaluation, post_run output finalization and integrator finalization',
                  native_process_timing_scope='whole GPUMD subprocess including startup and finalization; includes monitoring/polling overhead, excludes Python preparation and trajectory analysis',
                  trajectory_stride=1,rdf_stride=10,
                  neighbor_policy=neighbor_policy(system,artifact.backend,artifact.metadata['config']['cutoff_A']),
                  safety_check='Runtime output monitor plus force/overlap checks on every saved step',
                  health_monitor=health.report(),
                  neutrality={'maximum_absolute_residual_e':max(row['absolute_residual_e'] for row in neutrality),
                              'samples':len(neutrality),'all_within_recorded_tolerance':True,
                              'maximum_tolerance_e':max(row['tolerance_e'] for row in neutrality)} if neutrality else None,
                  limitations='Finite smoke trajectory only; no physical sampling validation')
    (out/'md_report.json').write_text(json.dumps(result,indent=2)+'\n')
    rdf=radial_distribution(frames[::10])
    rdf.update(equilibration_steps=0,sampling_interval_fs=protocol['timestep_fs']*10,
               first_sample_step=1,simulated_time_ps=steps*protocol['timestep_fs']/1000,
               physical_validation=False)
    (out/'rdf_smoke.json').write_text(json.dumps(rdf,indent=2)+'\n')
    return result
