"""Actual residual/total metrics, summed-force checks and genuine composite MD."""
import csv,json,time
from pathlib import Path
import numpy as np
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import Trajectory
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import Stationary
from compact_mlff.backends.base import Predictions
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.application import initialize_pilot_state
from compact_mlff.evaluation.metrics import error_metrics
from compact_mlff.evaluation.numerical import numerical_checks
from compact_mlff.evaluation.safety import inspect_state
from compact_mlff.evaluation.md import summarize_md
from compact_mlff.resources import gpu_serialized,utc
from compact_mlff.workflow.runner import records_for_role
from .composite import build_composite


@gpu_serialized
def verify_composite(artifact_path,directory,nve_steps=50,timestep_fs=.25,seed=20261115):
    import torch
    if type(nve_steps) is not int or nve_steps<2:raise ValueError('Finite explicit MD workload required')
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    calc,artifact=build_composite(artifact_path,restore_reference_gauge=False)
    manifest=json.loads(Path(artifact.metadata['config']['manifest']).read_text())
    parent=json.loads(Path(manifest['parent_manifest']).read_text())
    if sha256(manifest['parent_manifest'])!=manifest['parent_manifest_sha256']:
        raise ValueError('Original reference manifest changed')
    residual_records=records_for_role(manifest,'mace','valid')
    parent_map={r.id:r for r in records_for_role(parent,'mace','valid')}
    reference=[parent_map[r.id] for r in residual_records]
    energies=[];forces=[];res_energies=[];res_forces=[];component_rows=[]
    offset=artifact.metadata['energy_gauge']['offset_eV_per_atom']
    max_energy_sum_error=max_force_sum_error=0.
    for record in reference:
        a=record.atoms.copy();a.calc=calc
        torch.cuda.synchronize();force_start=time.perf_counter()
        e=float(a.get_potential_energy());f=a.get_forces()
        torch.cuda.synchronize();total_force_wall=time.perf_counter()-force_start
        parts=calc.component_results()
        max_energy_sum_error=max(max_energy_sum_error,abs(e-parts['physics_energy_eV']-parts['residual_energy_eV']))
        max_force_sum_error=max(max_force_sum_error,float(np.max(abs(f-parts['physics_forces_eV_per_A']-parts['residual_forces_eV_per_A']))))
        energies.append(e+len(a)*offset);forces.append(f)
        res_energies.append(parts['residual_energy_eV']+len(a)*offset);res_forces.append(parts['residual_forces_eV_per_A'])
        component_rows.append({'id':record.id,'physics_energy_eV':parts['physics_energy_eV'],
            'residual_energy_eV':res_energies[-1],'total_energy_eV':energies[-1],
            'physics_wall_s':parts['physics_wall_s'],'residual_wall_s':parts['residual_wall_s'],
            'total_force_wall_s':total_force_wall,
            'orchestration_wall_s':total_force_wall-parts['physics_wall_s']-parts['residual_wall_s'],
            'timing_scope':'Validation inference; includes synchronization and host transfer; not warmed repeated benchmark'})
    if max_energy_sum_error>1e-10 or max_force_sum_error>1e-10:
        raise RuntimeError('Composed E/F differs from evaluated component sum')
    total_metrics=error_metrics(reference,Predictions(np.asarray(energies),forces))
    residual_metrics=error_metrics(residual_records,Predictions(np.asarray(res_energies),res_forces))
    np.savez_compressed(out/'predictions.npz',ids=np.asarray([r.id for r in reference]),
        energy_eV=np.asarray(energies),forces_eV_per_A=np.stack(forces),
        residual_energy_eV=np.asarray(res_energies),residual_forces_eV_per_A=np.stack(res_forces))
    with (out/'p5_component_timings.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(component_rows[0]));writer.writeheader();writer.writerows(component_rows)
    # Reload the saved student and independently reconstruct its total potential.
    reloaded,_=build_composite(artifact_path,restore_reference_gauge=False)
    reload_atoms=reference[0].atoms.copy();reload_atoms.calc=reloaded
    reload_energy=float(reload_atoms.get_potential_energy());reload_force=reload_atoms.get_forces()
    reload_errors={'energy_eV':abs(reload_energy+len(reload_atoms)*offset-energies[0]),
                   'force_max_abs_eV_per_A':float(np.max(abs(reload_force-forces[0]))),
                   'tolerance':1e-10}
    reloaded.physical.evaluator.close();del reloaded,reload_atoms
    if max(reload_errors['energy_eV'],reload_errors['force_max_abs_eV_per_A'])>1e-10:
        raise RuntimeError('Reloaded composite differs from original checkpoint inference')
    record=min(reference,key=lambda r:abs(r.atoms.get_volume()-12.42**3))
    numerical=numerical_checks(record.atoms,calc,precision='float64',seed=seed)
    numerical.update(model_sha256=sha256(artifact.model_path),physics_fingerprint=calc.physical.expected,
                     energy_gauge='Constant residual training offset omitted from differentiation',
                     component_sum_max_errors={'energy_eV':max_energy_sum_error,'forces_eV_per_A':max_force_sum_error})
    numerical['checkpoint_reload_errors']=reload_errors
    (out/'p5_numerical_report.json').write_text(json.dumps(numerical,indent=2)+'\n')
    if numerical['status']!='PASS':raise RuntimeError('Total-potential numerical correctness gate failed')
    atoms=initialize_pilot_state(record.atoms,300.,seed);Stationary(atoms,preserve_temperature=False);atoms.calc=calc
    protocol={'starting_configuration_id':record.id,'starting_role':'validation',
        'seed':seed,'temperature_K':300.,'timestep_fs':timestep_fs,'nve_steps':nve_steps,
        'ensemble':'NVE','thermostat':None,'equilibration_steps':0,
        'COM_removal_preserves_temperature':False,
        'initial_actual_temperature_K':float(atoms.get_temperature()),
        'initial_positions_A':atoms.positions.tolist(),'initial_cell_A':atoms.cell.array.tolist(),
        'initial_momenta':atoms.get_momenta().tolist(),
        'model_sha256':sha256(artifact.model_path),'physics_fingerprint':calc.physical.expected}
    (out/'md_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    dynamics=VelocityVerlet(atoms,timestep_fs*units.fs);rows=[];initial=None
    with Trajectory(out/'trajectory.traj','w') as trajectory:
        def observe():
            nonlocal initial
            energy=float(atoms.get_potential_energy());force=atoms.get_forces();kinetic=float(atoms.get_kinetic_energy())
            if not np.isfinite([energy,kinetic]).all() or not np.isfinite(force).all():raise RuntimeError('Nonfinite composite MD state')
            if initial is None:initial=energy+kinetic
            if abs(energy+kinetic-initial)/len(atoms)>10.:raise RuntimeError('Composite MD energy diverged')
            minimum,maximum=inspect_state(atoms)
            parts=calc.component_results();step=int(dynamics.nsteps)
            rows.append({'step':step,'time_fs':step*timestep_fs,'potential_eV_shifted':energy,'kinetic_eV':kinetic,
                         'physics_eV':parts['physics_energy_eV'],'residual_eV_shifted':parts['residual_energy_eV'],
                         'temperature_K':float(atoms.get_temperature()),'minimum_distance_A':minimum,'max_force_eV_per_A':maximum})
            frame=atoms.copy();frame.info.update(nve_step=step)
            frame.calc=SinglePointCalculator(frame,energy=energy,forces=force);trajectory.write(frame)
            if step%25==0:
                with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'utc':utc(),'step':step,'total_steps':nve_steps})+'\n')
        dynamics.attach(observe,interval=1)
        torch.cuda.synchronize();start=time.perf_counter();dynamics.run(nve_steps);torch.cuda.synchronize();elapsed=time.perf_counter()-start
    with (out/'energies.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    drift=summarize_md([r['time_fs'] for r in rows],[r['potential_eV_shifted'] for r in rows],[r['kinetic_eV'] for r in rows],len(atoms))
    report={'status':'PASS','utc':utc(),'classification':'EXPLICIT_RESIDUAL','role':'validation',
            'verification_source_sha256':sha256(__file__),
            'model_sha256':sha256(artifact.model_path),'physics_fingerprint':calc.physical.expected,
            'manifest_sha256':sha256(artifact.metadata['config']['manifest']),
            'parent_manifest_sha256':manifest['parent_manifest_sha256'],
            'total_reference_metrics':total_metrics,'residual_label_metrics':residual_metrics,
            'numerical':numerical,'md':{**drift,'atoms':len(atoms),'steps':nve_steps,'timestep_fs':timestep_fs,
                'nominal_initial_temperature_K':300.,'initial_COM_removed':True,'ensemble':'NVE','thermostat':None,
                'elapsed_s':elapsed,'steps_per_s':nve_steps/elapsed,'gpu_force_inference':True,
                'physics_platform':'CPU native s-dftd3','student_platform':'CUDA MACE','gpu':torch.cuda.get_device_name(0),
                'timing_scope':'ASE loop with CPU physics, CUDA ML, synchronization, safety and trajectory I/O'},
            'G3':False,'holdout':'HISTORICALLY_SEEN; no new parsing/evaluation',
            'scope':'Engineering total-potential integration; short NVE is not experimental/thermodynamic validation'}
    (out/'p5_composite_report.json').write_text(json.dumps(report,indent=2)+'\n')
    calc.physical.evaluator.close()
    return report
