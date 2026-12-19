"""Measured application throughput of the exact registered total potentials."""
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import re
import subprocess
import time
import numpy as np
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary
from compact_mlff.data.split import sha256
from compact_mlff.resources import gpu_serialized, run_logged, utc
from .application import initialize_pilot_state
from .safety import inspect_state, NativeMDHealth
from .throughput import calculator_benchmark, neighbor_policy
from .water_dynamics import (atomic_json, initial_water, numerical_gate,
                             create_total_calculator, check_connectivity)
from compact_mlff.physics.water import infer_molecules


def composite_transfer_profile(system,calculator,directory,candidate):
    """Instrument one warmed actual force call, separate from throughput timing."""
    import torch
    out=Path(directory);out.mkdir(exist_ok=False)
    atoms=system.copy();atoms.calc=calculator;calculator.reset()
    atoms.get_potential_energy();atoms.get_forces();torch.cuda.synchronize();calculator.reset()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                               record_shapes=False,profile_memory=False) as profile:
        start=time.perf_counter();energy=atoms.get_potential_energy();forces=atoms.get_forces()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
    if not np.isfinite(energy) or not np.isfinite(forces).all():raise RuntimeError('Nonfinite profiled inference')
    profile.export_chrome_trace(str(out/'cpu_cuda_trace.json'))
    events=[{'name':event.name,'device_type':str(event.device_type),'duration_us':float(event.time_range.elapsed_us())}
            for event in profile.events() if 'memcpy' in event.name.lower()]
    transfers=[event for event in events if 'CUDA' in event['device_type']]
    parts=calculator.component_results()
    if not transfers:raise RuntimeError('Actual CUDA transfer events unavailable; inspect profiler/runtime')
    record={'status':'PASS','atoms':len(atoms),'model_sha256':candidate['model_sha256'],
        'physics_fingerprint':candidate['physics_fingerprint'],'CUDA_transfer_count':len(transfers),
        'CUDA_transfer_duration_sum_us':sum(event['duration_us'] for event in transfers),
        'instrumented_full_force_call_s':elapsed,'instrumented_physics_wall_s':parts['physics_wall_s'],
        'instrumented_residual_wall_s':parts['residual_wall_s'],
        'instrumented_unattributed_wall_s':elapsed-parts['physics_wall_s']-parts['residual_wall_s'],
        'events':events,'trace_sha256':sha256(out/'cpu_cuda_trace.json'),
        'scope':'One warmed instrumented total force call. CPU API and CUDA device event clocks can overlap; do not subtract event sums from MD or infer transfer-free model speed. Unattributed wall includes wrapper and profiler overhead. Uninstrumented repeated throughput is separate.'}
    atomic_json(out/'transfer_profile.json',record)
    return {'path':str(out/'transfer_profile.json'),'sha256':sha256(out/'transfer_profile.json'),
            'trace_sha256':record['trace_sha256'],'CUDA_transfer_count':len(transfers)}


def timing_summary(repetitions, natoms, timestep_fs):
    if len(repetitions)<3:raise ValueError('At least three measured repetitions required')
    cost=np.array([r['elapsed_s']/r['steps'] for r in repetitions])
    if not np.isfinite(cost).all() or np.any(cost<=0):raise ValueError('Invalid measured timing')
    speed=1/cost
    return {'MD_seconds_per_step':float(np.median(cost)),
        'steps_per_s_median':float(np.median(speed)),
        'steps_per_s_min':float(speed.min()),'steps_per_s_max':float(speed.max()),
        'steps_per_s_sample_std':float(speed.std(ddof=1)),
        'atom_steps_per_s_median':float(np.median(speed)*natoms),
        'ns_per_day_median':float(np.median(speed)*timestep_fs*86400/1e6),
        'benchmark_repeats':len(repetitions),'benchmark_measured':True}


def _ase_md(system,calculator,p,steps,out):
    import torch
    dt=p['md']['timestep_fs'];guards=p['md']['hard_crash_guards']
    atoms=initialize_pilot_state(system,p['domain']['temperature_K'],p['md']['initial_velocity_seed'])
    Stationary(atoms,preserve_temperature=False);atoms.calc=calculator
    molecules=infer_molecules(atoms)
    dynamics=Langevin(atoms,dt*units.fs,temperature_K=p['domain']['temperature_K'],
        friction=1/(100*units.fs),fixcm=False,rng=np.random.default_rng(p['md']['initial_velocity_seed']+1))
    # Warm the same graph/neighborhood, then reset to the identical initial state
    # for each repetition; compilation and setup costs remain separately recorded.
    atoms.get_forces();atoms.get_potential_energy();torch.cuda.synchronize()
    initial_energy=atoms.get_total_energy();rows=[]
    def observe():
        distance,force=inspect_state(atoms,guards['max_force_eV_A'],guards['min_distance_A'])
        check_connectivity(atoms,molecules,p['md']['chemical_envelope'])
        energy=atoms.get_total_energy();temperature=atoms.get_temperature()
        if not np.isfinite([energy,temperature]).all() or temperature>guards['max_temperature_K']:
            raise RuntimeError('Benchmark nonfinite/diverging state')
        if abs(energy-initial_energy)/len(atoms)>guards['max_energy_excursion_eV_atom']:
            raise RuntimeError('Benchmark severe energy excursion')
        rows.append({'step':dynamics.nsteps,'energy_eV':float(energy),
                     'temperature_K':float(temperature),'minimum_distance_A':distance,'max_force_eV_A':force})
    dynamics.attach(observe,interval=1)
    torch.cuda.synchronize();start=time.perf_counter();dynamics.run(steps);torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    atomic_json(out,{'samples':rows,'steps':steps,'elapsed_s':elapsed})
    return {'steps':steps,'elapsed_s':elapsed,'scope':'ASE NVT Langevin integration, per-step E/F/chemical guards and in-memory thermodynamics; post-run JSON serialization excluded; no trajectory output'}


def native_benchmark_commands(artifact,p,steps,warmup=100,stride=20):
    temperature=p['domain']['temperature_K']
    ensemble=f'ensemble nvt_lan {temperature} {temperature} {100/p["md"]["timestep_fs"]}'
    lines=[f'potential {artifact.model_path}']
    if artifact.backend=='qnep':lines+=['kspace ewald']
    # GPUMD resets its has_ensemble flag after every run, even when the next
    # run uses the identical thermostat. Preserve warmed coordinates/velocities.
    lines += [f'time_step {p["md"]["timestep_fs"]}',ensemble,f'run {warmup}',
              'dump_thermo 1',f'dump_xyz {stride} trajectory.xyz precision double velocity force'+(' charge' if artifact.backend=='qnep' else ''),
              ensemble,f'run {steps}']
    return '\n'.join(lines)+'\n'


def _native_md(system,artifact,p,steps,out):
    from calorine.gpumd import write_xyz
    from compact_mlff.backends.nep import GPUMD,NEPBackend,verify_nep_header,ROOT
    from ase.io import iread
    if not NEPBackend().check_environment().available:raise RuntimeError('Pinned GPUMD unavailable')
    cap=json.loads((ROOT/'runs/p0/capabilities.json').read_text())['gpumd']
    if sha256(GPUMD)!=cap['binary_hashes']['gpumd']:raise ValueError('Native binary changed')
    verify_nep_header(artifact.model_path,artifact.backend=='qnep')
    out.mkdir(parents=True,exist_ok=False)
    atoms=initialize_pilot_state(system,p['domain']['temperature_K'],p['md']['initial_velocity_seed'])
    Stationary(atoms,preserve_temperature=False);write_xyz(out/'model.xyz',atoms)
    warmup=100;stride=20;guards=p['md']['hard_crash_guards']
    (out/'run.in').write_text(native_benchmark_commands(artifact,p,steps,warmup,stride))
    health=NativeMDHealth(len(atoms),guards['max_force_eV_A'],guards['max_energy_excursion_eV_atom'],require_neutrality=artifact.backend=='qnep')
    execution=run_logged([str(GPUMD)],out/'execution',cwd=out,gpu=True,health_check=health,poll_interval_seconds=.5)
    text=(out/'execution/stdout.log').read_text()
    durations=re.findall(r'Time used for this run = ([0-9.eE+-]+) second',text)
    if len(durations)!=2 or 'number of GPUs = 1' not in text:raise RuntimeError('Unverified native warmup/timing output')
    thermo=np.loadtxt(out/'thermo.out',ndmin=2)
    if thermo.shape!=(steps,18) or not np.isfinite(thermo).all() or thermo[:,0].max()>guards['max_temperature_K']:
        raise RuntimeError('Invalid native benchmark thermodynamics')
    total=thermo[:,1]+thermo[:,2]
    if abs(total-total[0]).max()/len(atoms)>guards['max_energy_excursion_eV_atom']:raise RuntimeError('Native energy excursion')
    molecules=infer_molecules(atoms);count=0
    from .safety import neutrality_of
    for frame in iread(out/'trajectory.xyz',index=':',format='extxyz'):
        inspect_state(frame,guards['max_force_eV_A'],guards['min_distance_A'])
        check_connectivity(frame,molecules,p['md']['chemical_envelope'])
        if artifact.backend=='qnep':neutrality_of(frame)
        count+=1
    if count!=steps//stride:raise RuntimeError('Missing native benchmark trajectory samples')
    memory=[]
    for line in (out/'execution/progress.jsonl').read_text().splitlines():
        for gpu in json.loads(line).get('gpu_csv','').splitlines():
            fields=[field.strip() for field in gpu.split(',')]
            if len(fields)==4 and fields[0]=='0':memory.append(float(fields[2]))
    return {'steps':steps,'elapsed_s':float(durations[1]),'warmup_steps':warmup,
        'warmup_elapsed_s':float(durations[0]),'process_elapsed_s':execution['elapsed_s'],
        'GPU0_sampled_peak_memory_MiB':max(memory) if memory else None,'GPU_memory_samples':len(memory),
        'VRAM_scope':'Discrete wholeGPU0 memory observations during actual native process, .5second monitor cadence; includes other resident context allocations. Sampled maximum, not exact per-process peak.',
        'scope':'Native GPUMD integration loop with thermo every step and XYZ every20; startup, warmup and finalization excluded. Whole subprocess timing separately retained; cross-engine output/guard scopes differ.'}


@gpu_serialized
def benchmark_candidate(candidate,p,directory):
    """Finite frozen workload; never time an uncomposed residual student as total."""
    from compact_mlff.workflow.runner import load_artifact
    from compact_mlff.project import project_root
    if p['benchmark'].get('ensemble')!='NVT':raise ValueError('Frozen production NVT benchmark conditions required')
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    proof=numerical_gate(candidate);artifact=load_artifact(candidate['artifact'])
    if sha256(artifact.model_path)!=candidate['model_sha256']:raise ValueError('Model changed')
    import torch
    machine=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,power.limit,clocks.current.sm','--format=csv'],capture_output=True,text=True)
    report={'status':'RUNNING','candidate_id':candidate['candidate_id'],'model_sha256':candidate['model_sha256'],
        'physics_fingerprint':candidate.get('physics_fingerprint'),'model_bytes':candidate['model_bytes'],
        'protocol':p,'numerical_proof':proof,'started_utc':utc(),'measurements':[],
        'hardware_query':machine.stdout,'hardware_query_returncode':machine.returncode,
        'CPU_model':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()),
        'CPU_logical_processors':os.cpu_count(),'CPU_threads':{name:os.environ.get(name) for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},
        'RAM_MemTotal':next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:')),
        'software_versions':{name:version(name) for name in ['ase','mace-torch','calorine','numpy']},
        'training_config':artifact.metadata['config'],'artifact_sha256':candidate['artifact_sha256'],
        'upstream_capability_evidence':str(project_root()/'runs/p0/capabilities.json'),
        'upstream_capability_sha256':sha256(project_root()/'runs/p0/capabilities.json'),
        'GPU':torch.cuda.get_device_name(),'torch':torch.__version__,
        'runner_sha256':sha256(__file__),'GPU_force_inference':True,
        'comparison_scope':'Cross-engine application throughput only; no intrinsic network speedup',
        'timing_guard_scope':'ASE checks every step; native thermo every step and forces/connectivity every20steps. Output scopes differ and remain explicit.'}
    atomic_json(out/'benchmark.json',report)
    calculator=None;start=time.perf_counter()
    try:
        if artifact.backend=='mace':calculator,_=create_total_calculator(candidate)
        else:
            from compact_mlff.backends.nep import create_calculator
            calculator = create_calculator(artifact)
        report['calculator_setup_s']=time.perf_counter()-start
        if artifact.backend=='mace':
            model=calculator.residual.calculator.models[0] if hasattr(calculator,'residual') else calculator.models[0]
            report['model_parameter_count']=sum(parameter.numel() for parameter in model.parameters())
        base=initial_water(p)
        for expected,factors in zip(p['benchmark']['atom_counts'],p['benchmark']['replicate_factors']):
            system=base.repeat(factors)
            if len(system)!=expected:raise ValueError('Frozen benchmark replication mismatch')
            folder=out/str(expected);folder.mkdir()
            torch.cuda.reset_peak_memory_stats()
            force=calculator_benchmark(system,calculator,artifact.backend,warmup=3,calls=10,repeats=p['benchmark']['measured_repeats'])
            force['initialization_scope']=('Loaded CUDA calculator; warmed energy/force evaluation including host and neighbor overhead'
                if artifact.backend=='mace' else 'GPUNEP process-level energy/force latency; every uncached call includes subprocess startup, model loading and temporary file I/O. Not steady native kernel latency.')
            components={}
            if hasattr(calculator,'physical'):
                def reset_physics():
                    calculator.physical.reset();calculator.physical.evaluator.calculator.reset()
                components['physics']=calculator_benchmark(system,calculator.physical,'cpu_physics',warmup=3,calls=10,repeats=3,invalidate=reset_physics)
                # Reset the underlying MACE cache on every call. Resetting only
                # ResidualPart leaves its nested native calculator cached for an
                # unchanged geometry and would measure a cached lookup.
                components['residual']=calculator_benchmark(system,calculator.residual.calculator,'mace',warmup=3,calls=10,repeats=3)
                components['transfer_profile']=composite_transfer_profile(system,calculator,folder/'transfer_profile',candidate)
                components['transfer_orchestration_scope']='Total includes CPU physics and host/device orchestration. Components measured independently; timing differences are not additive. Actual P6 box/model CUDA transfers are profiled separately from repeated throughput.'
            repetitions=[]
            for index in range(p['benchmark']['measured_repeats']):
                steps=p['benchmark']['ASE_timed_steps' if artifact.backend=='mace' else 'GPUMD_timed_steps'][str(expected)]
                if artifact.backend=='mace':measurement=_ase_md(system,calculator,p,steps,folder/f'md_{index}.json')
                else:measurement=_native_md(system,artifact,p,steps,folder/f'md_{index}')
                repetitions.append(measurement)
            vram=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
            row={'atoms':expected,'replicate_factors':factors,'cell_A':system.cell.array.tolist(),
                'precision':'float64' if artifact.backend=='mace' else 'Native upstream mixed precision; numerical policy float32, double text output',
                'engine':'ASE/CUDA MACE' if artifact.backend=='mace' else 'native GPUMD',
                'timestep_fs':p['md']['timestep_fs'],'ensemble':'NVT',
                'thermostat':'ASE Langevin fixcm=False' if artifact.backend=='mace' else 'GPUMD nvt_lan; native RNG not externally seeded',
                'friction_time_fs':100.,
                'neighbor_policy':neighbor_policy(system,artifact.backend,artifact.metadata['config']['cutoff_A']),
                'force_only':force,'components':components,'MD_repetitions':repetitions,
                'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated() if artifact.backend=='mace' else None,
                'native_GPU0_sampled_peak_memory_MiB':max((r['GPU0_sampled_peak_memory_MiB'] for r in repetitions if r.get('GPU0_sampled_peak_memory_MiB') is not None),default=None),
                'GPU_memory_used_MiB_post_run':vram.stdout.strip(),'VRAM_scope':'Torch allocator peak excludes non-Torch/native allocations; post-run nvidia-smi is not native peak VRAM',
                **timing_summary(repetitions,expected,p['md']['timestep_fs'])}
            report['measurements'].append(row);atomic_json(out/'benchmark.json',report)
        report.update(status='PASS',finished_utc=utc())
    except Exception as error:
        report.update(status='FAIL',reason=f'{type(error).__name__}: {error}',finished_utc=utc())
        atomic_json(out/'benchmark.json',report);raise
    finally:
        if calculator is not None and hasattr(calculator,'physical'):calculator.physical.evaluator.close()
    atomic_json(out/'benchmark.json',report)
    return report
