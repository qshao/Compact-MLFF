"""Generate P5 comparison from verified total predictions, never residual-only scores."""
import csv
import json
from pathlib import Path

import numpy as np

from compact_mlff.backends.base import Predictions
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.metrics import error_metrics
from compact_mlff.resources import utc
from compact_mlff.workflow.runner import records_for_role


def load_json(path):
    return json.loads(Path(path).read_text())


def checked_predictions(path, expected_ids):
    """Require exact validation identity/order, unique IDs and finite shaped data."""
    with np.load(path, allow_pickle=False) as data:
        ids = data['ids'].tolist()
        if ids != list(expected_ids) or len(set(ids)) != len(ids):
            raise ValueError('Prediction IDs differ from frozen validation IDs/order')
        energy = data['energy_eV'].copy()
        forces = data['forces_eV_per_A'].copy()
    if not np.isfinite(energy).all() or not np.isfinite(forces).all():
        raise ValueError('Nonfinite total predictions')
    return Predictions(energy, list(forces))


def compare_p5(plain_artifact, plain_evaluation, residual_artifact, composite_directory, output, plain_md_directory):
    """Offline audit and paired metrics; reads original train/valid only, no holdout."""
    plain = load_json(plain_artifact)
    residual = load_json(residual_artifact)
    pe = load_json(plain_evaluation)
    directory = Path(composite_directory)
    composed = load_json(directory/'p5_composite_report.json')
    pm, rm = plain['metadata'], residual['metadata']
    if pm.get('residual') or pm.get('model_family','mace') != 'mace':
        raise ValueError('Comparator must be a plain local MACE total potential')
    if rm.get('potential_class') != 'EXPLICIT_RESIDUAL_STUDENT':
        raise ValueError('Real explicit residual student required')
    manifest_path = Path(rm['config']['manifest'])
    manifest = load_json(manifest_path)
    parent_path = Path(manifest['parent_manifest'])
    parent = load_json(parent_path)
    parent_hash = sha256(parent_path)
    if parent_hash != manifest['parent_manifest_sha256'] or parent_hash != sha256(pm['config']['manifest']):
        raise ValueError('Mismatched original reference manifest')
    if composed['status'] != 'PASS' or composed['numerical']['status'] != 'PASS' or not composed['md']['gpu_force_inference']:
        raise ValueError('Successful real composed numerical and GPU MD evidence required')
    if pe['status'] != 'PASS' or pe['role'] != 'valid' or pe['final_holdout']:
        raise ValueError('Plain comparison must use validation, not final holdout')
    if pe['manifest_sha256'] != parent_hash or composed['parent_manifest_sha256'] != parent_hash:
        raise ValueError('Evaluation reference manifest mismatch')
    if composed['manifest_sha256'] != sha256(manifest_path):
        raise ValueError('Residual manifest changed after verification')
    for report, artifact in [(pe,plain),(composed,residual)]:
        if report['model_sha256'] != sha256(artifact['model_path']):
            raise ValueError('Model changed after evaluation')
    physics = manifest['residual']
    if composed['physics_fingerprint'] != physics['physics_fingerprint'] or rm['residual'] != physics:
        raise ValueError('Subtraction/deployment physics mismatch')
    if sha256(physics['physics_config']) != physics['physics_config_sha256']:
        raise ValueError('Physics configuration changed')
    for role in ['train','valid']:
        if manifest['splits'][role] != parent['splits'][role]:
            raise ValueError('Full research split IDs required; smoke subsets cannot pass')
    matched = ['channels','epochs','patience','batch_size','cutoff_A','seed']
    for key in matched:
        if pm['config'][key] != rm['config'][key]:
            raise ValueError(f'Unmatched plain/residual training setting: {key}')
    native_settings={}
    for flag in ['--num_interactions','--num_channels','--max_L','--correlation','--r_max',
                 '--batch_size','--energy_weight','--forces_weight','--loss','--default_dtype',
                 '--device','--seed','--E0s']:
        values=[]
        for metadata in [pm,rm]:
            command=metadata['execution']['command']
            if flag not in command or command.index(flag)+1>=len(command):
                raise ValueError(f'Missing recorded upstream setting {flag}')
            values.append(command[command.index(flag)+1])
        if values[0]!=values[1]:
            raise ValueError(f'Unmatched upstream training setting {flag}')
        native_settings[flag]=values[0]
    reference = records_for_role(parent,'mace','valid')
    ids = [r.id for r in reference]
    plain_prediction = checked_predictions(Path(plain_evaluation).parent/'predictions.npz',ids)
    total_prediction = checked_predictions(directory/'predictions.npz',ids)
    plain_metrics = error_metrics(reference,plain_prediction)
    total_metrics = error_metrics(reference,total_prediction)
    for actual, recorded in [(plain_metrics,pe['metrics']),(total_metrics,composed['total_reference_metrics'])]:
        for group in ['energy_eV_per_configuration','energy_eV_per_atom','force_components_eV_per_A','force_vectors_eV_per_A']:
            for metric in ['MAE','RMSE']:
                if not np.isclose(actual[group][metric],recorded[group][metric],rtol=1e-10,atol=1e-10):
                    raise ValueError('Saved prediction metrics disagree with report')
    per_frame=[]
    for i,record in enumerate(reference):
        row={'id':record.id,'atoms':len(record.atoms),
             'reference_max_force_eV_per_A':float(np.linalg.norm(record.forces_eV_per_A,axis=1).max())}
        for name,pred in [('plain',plain_prediction),('composite',total_prediction)]:
            row[name+'_energy_error_eV_per_atom']=float((pred.energies_eV[i]-record.energy_eV)/len(record.atoms))
            row[name+'_force_component_RMSE_eV_per_A']=float(np.sqrt(np.mean((pred.forces_eV_per_A[i]-record.forces_eV_per_A)**2)))
            row[name+'_max_predicted_force_eV_per_A']=float(np.linalg.norm(pred.forces_eV_per_A[i],axis=1).max())
        per_frame.append(row)
    md_dir=Path(plain_md_directory)
    plain_md=load_json(md_dir/'md_report.json')
    plain_protocol=load_json(md_dir/'md_protocol.json')
    composite_protocol=load_json(directory/'md_protocol.json')
    if plain_md['status']!='PASS' or plain_md['model_sha256']!=pe['model_sha256']:
        raise ValueError('Plain MD evidence does not match the comparator')
    for key in ['starting_configuration_id','seed','temperature_K','timestep_fs','nve_steps','ensemble','thermostat']:
        if plain_protocol[key]!=composite_protocol[key]:
            raise ValueError(f'MD protocols differ: {key}')
    from ase.io.trajectory import Trajectory
    with Trajectory(md_dir/'trajectory.traj','r') as frames:
        initial=frames[0]
    if not np.allclose(initial.positions,composite_protocol['initial_positions_A'],rtol=0,atol=1e-10):
        raise ValueError('Initial MD coordinates differ')
    if not np.allclose(initial.cell.array,composite_protocol['initial_cell_A'],rtol=0,atol=1e-10):
        raise ValueError('Initial MD cells differ')
    velocity_difference=float(np.max(abs(initial.get_momenta()-np.asarray(composite_protocol['initial_momenta']))))
    md_comparison={'plain':plain_md,'composite':composed['md'],
        'same_geometry_seed_nominal_temperature_timestep_steps':True,
        'max_initial_momentum_difference_ase_units':velocity_difference,
        'plain_actual_initial_temperature_K':float(initial.get_temperature()),
        'composite_actual_initial_temperature_K':composite_protocol['initial_actual_temperature_K'],
        'limitation':'Plain COM removal preserves sampled temperature; composite does not rescale after COM removal. '
            'Timing scopes include different calculator/safety/I/O overhead; this is application throughput, not an intrinsic network speedup. '
            'Single P5 MD runs are not repeated steady-state benchmarks; P6 measures those separately.'}
    paths=[Path(plain_artifact),Path(plain_evaluation),Path(residual_artifact),
           directory/'p5_composite_report.json',directory/'predictions.npz',
           Path(plain_evaluation).parent/'predictions.npz',manifest_path,parent_path,
           md_dir/'md_report.json',md_dir/'md_protocol.json',directory/'md_protocol.json']
    report={'status':'PASS','generated_utc':utc(),'role':'validation','configurations':len(ids),
        'classification':{'plain':'LOCAL_ML','composite':'EXPLICIT_RESIDUAL'},
        'matched_training_settings':{key:pm['config'][key] for key in matched},
        'matched_upstream_settings':native_settings,
        'plain_total_metrics':plain_metrics,'composite_total_metrics':total_metrics,
        'residual_label_metrics':composed['residual_label_metrics'],
        'physics_fingerprint':physics['physics_fingerprint'],
        'evidence_sha256':{str(p.resolve()):sha256(p) for p in paths},
        'composite_md':composed['md'],
        'md_comparison':md_comparison,
        'holdout':'HISTORICALLY_SEEN; no new parsing/evaluation',
        'scientific_scope':'Selection-set in-distribution comparison; no independent trajectory or experimental validation',
        'application_validated':False}
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    (out/'P5_MATCHED_COMPARISON.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'P5_VALIDATION_PER_FRAME.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(per_frame[0]));writer.writeheader();writer.writerows(per_frame)
    lines=['# P5 matched validation comparison','',report['scientific_scope']+'.',
        'The table uses reconstructed total reference errors. Residual-label errors are retained separately in JSON.',
        '', '| Potential | E RMSE (meV/atom) | F component RMSE (meV/Å) |', '|---|---:|---:|']
    for label,metrics in [('Plain local MACE',plain_metrics),('D3 + residual MACE',total_metrics)]:
        lines.append(f"| {label} | {1000*metrics['energy_eV_per_atom']['RMSE']:.6f} | {1000*metrics['force_components_eV_per_A']['RMSE']:.6f} |")
    lines += ['', 'No physical-property acceptance or speed improvement is implied. CPU D3 overhead is included in composite MD timing.',
        'See per-frame CSV for reference high-force geometries, prediction errors and force maxima.', '',
        f"Plain application MD: {plain_md['steps_per_s']:.6f} steps/s; composed: {composed['md']['steps_per_s']:.6f} steps/s.",
        md_comparison['limitation']]
    (out/'P5_MATCHED_COMPARISON.md').write_text('\n'.join(lines)+'\n')
    return report
