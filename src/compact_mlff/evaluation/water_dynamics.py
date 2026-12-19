"""NVT water sampling with real health guards and lossless stochastic checkpoints."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from ase import Atoms,units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import Stationary

from compact_mlff.data.split import sha256
from compact_mlff.physics.water import infer_molecules
from compact_mlff.resources import utc,gpu_serialized
from .application import initialize_pilot_state
from .safety import inspect_state


class DomainFailure(RuntimeError):
    """Trajectory left the predeclared nonreactive application envelope."""


def json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as handle:
        json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)


def check_connectivity(atoms,molecules,envelope):
    """Short native neighbor search; periodic images never break molecular IDs."""
    try:
        from matscipy.neighbours import neighbour_list
    except ImportError:
        from ase.neighborlist import neighbor_list as neighbour_list
    i,j,d=neighbour_list('ijd',atoms,cutoff=2.)
    z=atoms.numbers;selected=(z[i]==1)&(z[j]==8);i,j,d=i[selected],j[selected],d[selected]
    for oxygen,*hydrogens in molecules:
        for hydrogen in hydrogens:
            indices=np.flatnonzero(i==hydrogen)
            if not len(indices):raise DomainFailure('Hydrogen has no oxygen within2Angstrom')
            order=indices[np.argsort(d[indices])];first=order[0]
            if int(j[first])!=oxygen:raise DomainFailure('Water molecular connectivity changed')
            distance=float(d[first]);second=float(d[order[1]]) if len(order)>1 else 2.
            if not envelope['OH_distance_min_A']<=distance<=envelope['OH_distance_max_A']:
                raise DomainFailure('OH distance left the configured nonreactive envelope')
            if second-distance<envelope['unique_nearest_O_gap_A']:
                raise DomainFailure('Ambiguous/shared proton left the configured nonreactive envelope')


def save_checkpoint(out,atoms,step,rng,binding,molecules,initial_total_eV=None):
    out=Path(out);folder=out/'checkpoints';folder.mkdir(exist_ok=True)
    target=folder/f'step-{step:08d}.npz';temporary=target.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle,numbers=atoms.numbers,positions_A=atoms.positions,
            cell_A=atoms.cell.array,pbc=atoms.pbc,momenta=atoms.get_momenta(),masses=atoms.get_masses())
        handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,target)
    metadata={'step':step,'state_file':str(target.resolve()),'state_sha256':sha256(target),
              'rng_state':rng.bit_generator.state,'binding':binding,'molecules':molecules,
              'source_run':str(out.resolve()),'utc':utc(),
              'initial_total_eV':initial_total_eV,
              'scope':'Completed-step state and thermostat RNG; upstream GPU roundoff may prevent bit-identical long trajectories'}
    pointer=folder/f'step-{step:08d}.json';atomic_json(pointer,metadata)
    atomic_json(out/'checkpoint.json',metadata)
    return metadata


def load_checkpoint(path,binding):
    path=Path(path);meta=json.loads(path.read_text())
    if meta['binding']!=binding:raise ValueError('Checkpoint model/physics/protocol/implementation changed')
    if sha256(meta['state_file'])!=meta['state_sha256']:raise ValueError('Checkpoint state changed')
    status_path=Path(meta['source_run'])/'run_status.json'
    if status_path.exists():
        status=json.loads(status_path.read_text())
        if status['status'] in ['NVT_STABLE','MD_SMOKE_STABLE','FAILED_HEALTH']:
            raise ValueError('Cannot resume a completed or physically rejected trajectory')
        if status['status']=='RUNNING':
            try:os.kill(status['pid'],0)
            except ProcessLookupError:pass
            else:raise ValueError('Original NVT process is still alive; do not duplicate it')
    with np.load(meta['state_file'],allow_pickle=False) as data:
        atoms=Atoms(numbers=data['numbers'],positions=data['positions_A'],cell=data['cell_A'],pbc=data['pbc'])
        atoms.set_masses(data['masses']);atoms.set_momenta(data['momenta'])
    rng=np.random.default_rng();rng.bit_generator.state=meta['rng_state']
    return atoms,rng,meta


def _run_ase_nvt(initial,calculator,protocol,directory,binding,*,resume=None,stop_after=None,scope='PRODUCTION',use_gpu=True,ensemble='NVT'):
    """Private CPU synthetic restart tests use scope=SYNTHETIC_RESTART_TEST only."""
    if not use_gpu and scope!='SYNTHETIC_RESTART_TEST':raise ValueError('Real P6 force inference must use CUDA')
    if stop_after is not None and scope not in ['SMOKE_TEST_ONLY','SYNTHETIC_RESTART_TEST']:
        raise ValueError('No arbitrary production time/step cap is supported')
    p=protocol['md'];nvt=p['nvt'];dt=p['timestep_fs'];total=nvt['equilibration_steps']+nvt['production_steps']
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    binding={**binding,'workload_sha256':json_hash(protocol),'runner_sha256':sha256(__file__)}
    if resume:
        atoms,rng,checkpoint=load_checkpoint(resume,binding);start_step=checkpoint['step'];molecules=checkpoint['molecules']
        initial_total=checkpoint['initial_total_eV']
        if start_step>=total:raise ValueError('Checkpoint already completed configured workload')
    else:
        atoms=initialize_pilot_state(initial,protocol['domain']['temperature_K'],p['initial_velocity_seed'])
        Stationary(atoms,preserve_temperature=p['COM_removal_preserves_temperature'])
        rng=np.random.default_rng(p['initial_velocity_seed']+1);start_step=0;molecules=infer_molecules(atoms)
        initial_total=None
    for name in ['force','forces']:atoms.arrays.pop(name,None)
    if atoms.constraints:raise ValueError('Flexible unconstrained water required')
    atoms.calc=calculator
    synchronize=(__import__('torch').cuda.synchronize if use_gpu else lambda:None)
    if ensemble not in ['NVT','NVE']:raise ValueError('Only NVT/NVE supported; no unverified pressure mode')
    dynamics=(Langevin(atoms,dt*units.fs,temperature_K=protocol['domain']['temperature_K'],
                      friction=1/(100*units.fs),fixcm=False,rng=rng) if ensemble=='NVT'
              else VelocityVerlet(atoms,dt*units.fs))
    dynamics.nsteps=start_step
    cell0=atoms.cell.array.copy();target=min(total,stop_after) if stop_after is not None else total
    if target<=start_step:raise ValueError('Restart target must advance completed steps')
    record={'status':'RUNNING','pid':os.getpid(),'started_utc':utc(),'scope':scope,
        'protocol':protocol,'binding':binding,'start_step':start_step,'target_step':total,
        'resume_checkpoint':str(Path(resume).resolve()) if resume else None,
        'resume_metadata_sha256':json_hash(checkpoint) if resume else None,
        'resume_source':checkpoint['source_run'] if resume else None,
        'GPU_force_inference':use_gpu,'ensemble':ensemble,'thermostat':'ASE Langevin' if ensemble=='NVT' else None,
        'thermostat_friction_time_fs':100. if ensemble=='NVT' else None,
        'thermostat_seed':p['initial_velocity_seed']+1,'thermostat_fixcm':False,
        'COM_scope':'Initial COM removed only; unconstrained canonical Langevin (NVT) or conservative Verlet (NVE)',
        'restart_scope':'Completed positions/momenta/cell/masses and PCG64 state; checkpoints require same model/physics/protocol/runner',
        'health_guard_stride_steps':1,'chemical_guard_stride_steps':1,
        'trajectory_stride_steps':nvt['sampling_stride_steps']}
    atomic_json(out/'run_status.json',record)
    columns=['step','time_fs','potential_eV_shifted','kinetic_eV','temperature_K','minimum_distance_A','max_force_eV_per_A']
    latest={};minimum=np.inf;maximum=0.;last_checkpoint=None
    synchronize();start=time.perf_counter()
    try:
        with Trajectory(out/'trajectory.traj','w') as trajectory,(out/'thermo.csv').open('w') as thermo:
            writer=csv.DictWriter(thermo,fieldnames=columns);writer.writeheader()
            def observe():
                nonlocal minimum,maximum,last_checkpoint,initial_total
                step=int(dynamics.nsteps);energy=float(atoms.get_potential_energy());force=atoms.get_forces()
                kinetic=float(atoms.get_kinetic_energy());temperature=float(atoms.get_temperature())
                if not np.isfinite([energy,kinetic,temperature]).all() or not np.isfinite(force).all():raise DomainFailure('Nonfinite NVT state')
                if temperature>p['hard_crash_guards']['max_temperature_K']:raise DomainFailure('Diverging NVT temperature')
                if initial_total is None:initial_total=energy+kinetic
                if abs(energy+kinetic-initial_total)/len(atoms)>p['hard_crash_guards']['max_energy_excursion_eV_atom']:
                    raise DomainFailure('Severe total energy excursion; NVT bound is a crash guard, not a conservation claim')
                if not np.allclose(atoms.cell.array,cell0,rtol=0,atol=1e-9):raise DomainFailure('NVT cell unexpectedly changed')
                try:
                    distance,maxforce=inspect_state(atoms,p['hard_crash_guards']['max_force_eV_A'],p['hard_crash_guards']['min_distance_A'])
                except RuntimeError as error:
                    raise DomainFailure(str(error)) from error
                check_connectivity(atoms,molecules,p['chemical_envelope'])
                minimum=min(minimum,distance);maximum=max(maximum,maxforce)
                if step%nvt['sampling_stride_steps']==0:
                    frame=atoms.copy();frame.info.update(p6_step=step,p6_stage='PRODUCTION' if step>nvt['equilibration_steps'] else 'EQUILIBRATION')
                    frame.calc=SinglePointCalculator(frame,energy=energy,forces=force);trajectory.write(frame)
                    writer.writerow(dict(zip(columns,[step,step*dt,energy,kinetic,temperature,distance,maxforce])));thermo.flush()
                if step%nvt['checkpoint_stride_steps']==0 or step==target:
                    last_checkpoint=save_checkpoint(out,atoms,step,rng,binding,molecules,initial_total)
                    thermo.flush();os.fsync(thermo.fileno())
                if step%25==0 or step==target:
                    with (out/'progress.jsonl').open('a') as handle:handle.write(json.dumps({'utc':utc(),'step':step,'total_steps':total})+'\n')
                latest['step']=step
            dynamics.attach(observe,interval=1)
            if start_step:observe()
            dynamics.run(target-start_step);synchronize()
        status='CHECKPOINTED' if target<total else 'NVT_STABLE' if scope=='PRODUCTION' else 'MD_SMOKE_STABLE'
        record.update(status=status,completed_step=int(dynamics.nsteps),elapsed_s=time.perf_counter()-start,
                      minimum_distance_A=minimum,maximum_force_eV_per_A=maximum,
                      latest_checkpoint=str(out/'checkpoint.json'),finished_utc=utc())
    except Exception as error:
        record.update(status='FAILED_HEALTH' if isinstance(error,DomainFailure) else 'FAILED_RUNTIME',
                      reason=f'{type(error).__name__}: {error}',completed_step=int(dynamics.nsteps),finished_utc=utc())
        atomic_json(out/'run_status.json',record);raise
    atomic_json(out/'run_status.json',record)
    return record


def trajectory_segments(directory):
    """Return chronological segments with exclusive lower and inclusive upper bounds."""
    current = Path(directory).resolve()
    seen = set()
    segments = []
    child = None
    while True:
        if current in seen:
            raise ValueError('Cyclic trajectory continuation chain')
        seen.add(current)
        record = json.loads((current / 'run_status.json').read_text())
        parent = record.get('resume_source')
        start = record.get('start_step', 0)
        if type(start) is not int or start < 0 or (not parent and start != 0):
            raise ValueError('Invalid trajectory start step')
        end = None if child is None else child['start_step']
        if child is not None:
            for key in ('binding', 'ensemble', 'protocol', 'target_step', 'scope'):
                if record.get(key) != child.get(key):
                    raise ValueError(f'Restart changed trajectory {key}')
            if end < start or end > record.get('completed_step', end):
                raise ValueError('Restart step outside parent trajectory')
            if 'binding' in child:
                pointer = child.get('resume_checkpoint')
                if not pointer:
                    raise ValueError('Missing restart checkpoint')
                meta = json.loads(Path(pointer).read_text())
                state = current / 'checkpoints' / f'step-{end:08d}.npz'
                if (Path(meta['source_run']).resolve() != current or meta['step'] != end
                        or meta['binding'] != child['binding']
                        or Path(meta['state_file']).resolve() != state
                        or sha256(state) != meta['state_sha256']
                        or ('resume_metadata_sha256' in child
                            and json_hash(meta) != child['resume_metadata_sha256'])):
                    raise ValueError('Restart checkpoint differs from parent state')
        segments.append((current, start if parent else -1, end))
        if not parent:
            return segments[::-1]
        child = record
        current = Path(parent).resolve()


def _segment_samples(samples, step_of, lower, upper):
    """Discard the repeated resume state and any stale tail after rollback."""
    previous = lower
    for sample in samples:
        step = int(step_of(sample))
        if upper is not None and step > upper:
            break
        if step == lower and previous == lower:
            continue
        if step <= previous:
            raise ValueError('Non-increasing trajectory steps')
        yield sample, step
        previous = step


def sampling_frames(directory):
    """Join ASE samples once per step, even after multiple rollbacks."""
    frames, steps = [], []
    for path, lower, upper in trajectory_segments(directory):
        with Trajectory(path / 'trajectory.traj', 'r') as trajectory:
            for frame, step in _segment_samples(trajectory, lambda f: f.info['p6_step'], lower, upper):
                frames.append(frame)
                steps.append(step)
    return frames, steps


def numerical_gate(candidate,*,require_pass=True):
    """Existing exact-checkpoint proofs may be reused; C5 requires its real proof."""
    from compact_mlff.project import project_root
    root=project_root();cid=candidate['candidate_id']
    paths={'C0':'runs/research_mace_verified_001_numerical/numerical_validation.json',
           'C1':'runs/research_nep_verified_001_numerical/numerical_validation.json',
           'C2':'runs/research_maceles_verified_001_numerical/numerical_validation.json',
           'C3':'runs/research_qnep_verified_001_numerical/numerical_validation.json',
           'C4':'runs/p5/composite_research_small_verified_001/p5_numerical_report.json',
           'C5':'runs/p6/residual_tiny_verified_001/p5_numerical_report.json'}
    path=root/paths[cid];report=json.loads(path.read_text())
    if report['model_sha256']!=candidate['model_sha256'] or report['status'] not in ['PASS','FAIL']:
        raise ValueError('A passing numerical proof bound to this exact total model is required')
    if require_pass and report['status']!='PASS':raise ValueError('Actual total-potential numerical gate failed')
    if cid in ['C4','C5'] and report.get('physics_fingerprint')!=candidate.get('physics_fingerprint'):
        raise ValueError('Numerical proof physical Hamiltonian differs from registered residual model')
    return {'path':str(path),'sha256':sha256(path),'status':report['status']}


def thermodynamic_rows(directory):
    """Join thermodynamics on the same restart boundaries as ASE coordinates."""
    rows = []
    for path, lower, upper in trajectory_segments(directory):
        with (path / 'thermo.csv').open() as handle:
            samples = _segment_samples(csv.DictReader(handle), lambda row: row['step'], lower, upper)
            rows.extend(row for row, _ in samples)
    return rows


def create_total_calculator(candidate):
    """Actual CUDA calculator, preserving native coupled LES and residual add-back."""
    import torch
    from compact_mlff.workflow.runner import load_artifact
    artifact=load_artifact(candidate['artifact'])
    if sha256(artifact.model_path)!=candidate['model_sha256']:raise ValueError('Model changed after registration')
    if artifact.metadata.get('residual'):
        from compact_mlff.residual.composite import build_composite
        calculator,_=build_composite(candidate['artifact'],restore_reference_gauge=False)
    else:
        from mace.calculators import MACECalculator
        from compact_mlff.backends.les import assert_model_architecture,check_les_environment
        if artifact.backend!='mace':raise ValueError('Native GPUMD models cannot use an ASE MACE calculator')
        if artifact.metadata['config'].get('architecture')=='MACELES':check_les_environment()
        calculator=MACECalculator(model_paths=str(artifact.model_path),device='cuda',default_dtype='float64')
        assert_model_architecture(calculator.models[0],artifact.metadata['config'])
        if next(calculator.models[0].parameters()).device.type!='cuda':raise RuntimeError('CUDA force path required')
    return calculator,artifact


def initial_water(protocol):
    from compact_mlff.workflow.runner import records_for_role
    parent=json.loads(Path(protocol['reference']['parent_manifest']).read_text())
    if sha256(protocol['reference']['parent_manifest'])!=protocol['reference']['parent_manifest_sha256']:
        raise ValueError('Reference manifest changed')
    records=records_for_role(parent,'mace','valid')
    chosen=[row for row in records if row.id==protocol['domain']['starting_configuration_id']]
    if len(chosen)!=1:raise ValueError('Frozen initial validation configuration missing')
    atoms=chosen[0].atoms.copy()
    if not np.allclose(atoms.cell.array,protocol['domain']['initial_cell_A'],rtol=0,atol=1e-9):
        raise ValueError('Frozen initial cell changed')
    if protocol['domain'].get('initial_geometry_preparation'):
        from .water_initialization import prepare_water_geometry
        atoms=prepare_water_geometry(atoms,protocol['domain']['initial_geometry_preparation'])
        check_connectivity(atoms,infer_molecules(atoms),protocol['md']['chemical_envelope'])
    return atoms


def native_commands(artifact,protocol,ensemble='NVT'):
    p=protocol['md'];nvt=p['nvt'];temperature=protocol['domain']['temperature_K']
    total=nvt['equilibration_steps']+nvt['production_steps'];stride=nvt['sampling_stride_steps']
    lines=[f'potential {artifact.model_path}']
    if artifact.backend=='qnep':lines+=['kspace ewald']
    lines+=[f'time_step {p["timestep_fs"]}']
    if ensemble=='NVT':lines+=[f'ensemble nvt_lan {temperature} {temperature} {100/p["timestep_fs"]}']
    elif ensemble=='NVE':lines+=['ensemble nve']
    else:raise ValueError('Unsupported native ensemble')
    # One continuous run: no resetting thermostat or measurement actions at the
    # equilibration boundary. Exact Time= metadata determines production samples.
    lines+=['dump_thermo 1',f'dump_xyz {stride} trajectory.xyz precision double velocity force'+(' charge' if artifact.backend=='qnep' else ''),f'run {total}']
    return '\n'.join(lines)+'\n'


def _run_native(initial,artifact,protocol,directory,binding,scope,ensemble):
    from calorine.gpumd import write_xyz
    from ase.io import iread
    from compact_mlff.backends.nep import GPUMD,NEPBackend,verify_nep_header,ROOT
    from compact_mlff.resources import run_logged
    from .application import check_pilot_temperature
    from .safety import NativeMDHealth,latest_xyz,neutrality_of
    if not NEPBackend().check_environment().available:raise RuntimeError('Verified native runtime unavailable')
    capability=json.loads((ROOT/'runs/p0/capabilities.json').read_text())['gpumd']
    if sha256(GPUMD)!=capability['binary_hashes']['gpumd']:raise ValueError('Verified native binary changed')
    verify_nep_header(artifact.model_path,artifact.backend=='qnep')
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    p=protocol['md'];nvt=p['nvt'];total=nvt['equilibration_steps']+nvt['production_steps']
    atoms=initialize_pilot_state(initial,protocol['domain']['temperature_K'],p['initial_velocity_seed'])
    Stationary(atoms,preserve_temperature=p['COM_removal_preserves_temperature']);molecules=infer_molecules(atoms)
    write_xyz(out/'model.xyz',atoms);(out/'run.in').write_text(native_commands(artifact,protocol,ensemble))
    guards=p['hard_crash_guards'];health=NativeMDHealth(len(atoms),guards['max_force_eV_A'],
        guards['max_energy_excursion_eV_atom'],require_neutrality=artifact.backend=='qnep')
    record={'status':'RUNNING','pid':os.getpid(),'scope':scope,'protocol':protocol,'binding':binding,'ensemble':ensemble,
        'GPU_force_inference':None,'thermostat':'GPUMD native Langevin' if ensemble=='NVT' else None,
        'thermostat_damping_fs':100. if ensemble=='NVT' else None,'trajectory_stride_steps':nvt['sampling_stride_steps'],
        'thermostat_seed':None,'thermostat_seed_policy':'Pinned GPUMD uses wall-clock srand and internal curand; no exposed seed override',
        'restart_scope':'Native RNG state not serialized; interrupted native NVT needs fresh equilibration in a new run',
        'started_utc':utc()}
    atomic_json(out/'run_status.json',record)
    health_failure=None
    def monitor(directory):
        nonlocal health_failure
        try:
            health(directory);check_pilot_temperature(Path(directory)/'thermo.out',guards['max_temperature_K'])
            frame=latest_xyz(Path(directory)/'trajectory.xyz',len(atoms))
            if frame is not None:
                check_connectivity(frame,molecules,p['chemical_envelope'])
                if not np.allclose(frame.cell.array,atoms.cell.array,rtol=0,atol=1e-6):raise DomainFailure('Native fixed cell changed')
        except RuntimeError as error:
            health_failure=str(error);raise DomainFailure(str(error)) from error
    try:
        execution=run_logged([str(GPUMD)],out/'execution',cwd=out,gpu=True,health_check=monitor,poll_interval_seconds=.5)
        table=np.loadtxt(out/'thermo.out',ndmin=2)
        if table.shape!=(total,18) or not np.isfinite(table).all():raise DomainFailure('Native thermodynamics incomplete/nonfinite')
        if table[:,0].max()>guards['max_temperature_K']:raise DomainFailure('Native temperature exceeded crash guard')
        native_total=table[:,1]+table[:,2]
        if np.max(abs(native_total-native_total[0]))/len(atoms)>guards['max_energy_excursion_eV_atom']:
            raise DomainFailure('Native severe energy excursion')
        text=(out/'execution/stdout.log').read_text()
        if 'number of GPUs = 1' not in text:raise RuntimeError('Real native GPU execution not confirmed')
        record['GPU_force_inference']=True
        minimum=np.inf;maximum=0.;count=0
        with Trajectory(out/'trajectory.traj','w') as output,(out/'thermo.csv').open('w') as handle:
            columns=['step','time_fs','potential_eV_shifted','kinetic_eV','temperature_K','minimum_distance_A','max_force_eV_per_A']
            writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
            for frame in iread(out/'trajectory.xyz',index=':',format='extxyz'):
                time_fs=float(frame.info['Time']);step=int(round(time_fs/p['timestep_fs']))
                count+=1
                if step!=count*nvt['sampling_stride_steps'] or not np.isclose(time_fs,step*p['timestep_fs'],atol=1e-7,rtol=0):
                    raise DomainFailure('Native sampled Time grid differs from configured integration')
                try:distance,force=inspect_state(frame,guards['max_force_eV_A'],guards['min_distance_A'])
                except RuntimeError as error:raise DomainFailure(str(error)) from error
                check_connectivity(frame,molecules,p['chemical_envelope'])
                if artifact.backend=='qnep':neutrality_of(frame)
                if 'vel' in frame.arrays:frame.set_velocities(frame.arrays['vel']/units.fs)
                frame.info.update(p6_step=step,p6_stage='PRODUCTION' if step>nvt['equilibration_steps'] else 'EQUILIBRATION')
                output.write(frame);thermo=table[step-1]
                writer.writerow(dict(zip(columns,[step,time_fs,thermo[2],thermo[1],thermo[0],distance,force])))
                minimum=min(minimum,distance);maximum=max(maximum,force)
        if count!=total//nvt['sampling_stride_steps']:raise DomainFailure('Native trajectory sample count differs')
        record.update(status='NVT_STABLE' if scope=='PRODUCTION' else 'MD_SMOKE_STABLE',completed_step=total,
                      minimum_distance_A=minimum,maximum_force_eV_per_A=maximum,execution=execution,finished_utc=utc())
    except Exception as error:
        record.update(status='FAILED_HEALTH' if isinstance(error,DomainFailure) or health_failure else 'FAILED_RUNTIME',reason=f'{type(error).__name__}: {error}',finished_utc=utc())
        atomic_json(out/'run_status.json',record);raise
    atomic_json(out/'run_status.json',record)
    return record


@gpu_serialized
def run_candidate_dynamics(candidate,protocol,directory,*,phase='NVT',smoke_steps=None,resume=None,stop_after=None):
    import copy
    from compact_mlff.workflow.runner import load_artifact
    from .property_water import analyze_water_frames
    gate=numerical_gate(candidate);initial=initial_water(protocol);actual=copy.deepcopy(protocol)
    artifact=load_artifact(candidate['artifact'])
    if sha256(artifact.model_path)!=candidate['model_sha256']:raise ValueError('Registered model changed')
    scope='PRODUCTION';ensemble=phase
    if phase=='NVE':
        scope='NVE_STABILITY';actual['md']['nvt'].update(equilibration_steps=0,production_steps=actual['md']['nve_steps'],sampling_stride_steps=1)
    elif phase!='NVT':raise ValueError('Unsupported phase')
    if smoke_steps is not None:
        if type(smoke_steps) is not int or smoke_steps<8 or smoke_steps%4:raise ValueError('Explicit smoke workload multiple of4, >=8 required')
        scope='SMOKE_TEST_ONLY';actual['md']['nvt'].update(equilibration_steps=smoke_steps//2,
            production_steps=smoke_steps//2,sampling_stride_steps=2,production_block_steps=smoke_steps//4,checkpoint_stride_steps=4)
    binding={'candidate_id':candidate['candidate_id'],'model_sha256':candidate['model_sha256'],
             'physics_fingerprint':candidate.get('physics_fingerprint'),'frozen_protocol_content_sha256':json_hash(protocol),
             'numerical_proof':gate,'phase':phase}
    if artifact.backend=='mace':
        calculator,_=create_total_calculator(candidate)
        try:record=_run_ase_nvt(initial,calculator,actual,directory,binding,resume=resume,stop_after=stop_after,scope=scope,use_gpu=True,ensemble=ensemble)
        finally:
            if hasattr(calculator,'physical'):calculator.physical.evaluator.close()
    else:
        if resume or stop_after is not None:raise ValueError('Native thermostat RNG restart not implemented; fresh equilibration required')
        record=_run_native(initial,artifact,actual,directory,binding,scope,ensemble)
    out=Path(directory)
    if record['status'] in ['NVT_STABLE','MD_SMOKE_STABLE'] and phase=='NVT':
        frames,steps=sampling_frames(out)
        if len([step for step in steps if step>actual['md']['nvt']['equilibration_steps']])>=4:
            rdf=analyze_water_frames(frames,steps,actual)
            rdf.update(model_sha256=candidate['model_sha256'],candidate_id=candidate['candidate_id'],scope=scope)
            atomic_json(out/'water_rdf.json',rdf)
    if phase=='NVE' and record['status']=='MD_SMOKE_STABLE':
        from .md_stability import drift_uncertainty
        rows=thermodynamic_rows(out)
        drift=drift_uncertainty(
            [float(r['time_fs']) for r in rows],[float(r['potential_eV_shifted']) for r in rows],
            [float(r['kinetic_eV']) for r in rows],len(initial))
        atomic_json(out/'nve_stability.json',{**drift,'model_sha256':candidate['model_sha256'],
            'integration_duration_ps':actual['md']['nvt']['production_steps']*actual['md']['timestep_fs']/1000,
            'scope':'Engineering NVE; no structural acceptance. Native first saved sample follows step1; measured span explicitly separate from integrated duration.'})
    return record
