"""Local P5 research bundle: require real composed evidence and tested source."""
import json
from pathlib import Path
import shutil
import subprocess

from compact_mlff.data.split import sha256
from compact_mlff.physics.registry import create_physics
from compact_mlff.residual.composite import verify_residual_artifact
from compact_mlff.resources import utc
from .bundle import bundle_inventory,copy_files,copy_training
from .runner import load_artifact


def read_json(path):
    return json.loads(Path(path).read_text())


def export_md_protocol(protocol,source_sha256):
    """Retain scientific box metadata while omitting initial atomic coordinates."""
    exported=dict(protocol)
    for name in ['initial_positions_A','initial_momenta']:
        exported.pop(name,None)
    exported['original_protocol_sha256']=source_sha256
    exported['initial_reference_coordinates_omitted']=True
    return exported


def checked_source_snapshot(path,installed_modules):
    path=Path(path);snapshot=read_json(path);source=Path(snapshot['source'])
    if snapshot['test_returncode']!=0:
        raise ValueError('Source checkout tests did not pass')
    files=dict(snapshot['files'])
    required=['src/compact_mlff/physics/d3.py','src/compact_mlff/residual/composite.py',
              'src/compact_mlff/workflow/p5_reports.py','src/compact_mlff/workflow/p5_package.py',
              'requirements.physics.lock','docs/P5_REPRODUCE.md']
    if not all(name in files for name in required):
        raise ValueError('Source snapshot does not contain the completed P5 implementation')
    for name,digest in files.items():
        if not (source/name).resolve().is_relative_to(source.resolve()) or sha256(source/name)!=digest:
            raise ValueError(f'Source snapshot changed: {name}')
    expected={name.removeprefix('src/compact_mlff/'):digest for name,digest in files.items()
              if name.startswith('src/compact_mlff/') and name.endswith('.py')}
    if expected!=installed_modules:
        raise ValueError('Independently installed wheel differs from tested source snapshot')
    def git(*args):
        return subprocess.check_output(['git','-C',str(source),*args],text=True).strip()
    if git('rev-parse','HEAD')!=snapshot['git_commit'] or git('status','--porcelain'):
        raise ValueError('Tested Git checkout changed')
    if sha256(path.parent/'source.bundle')!=snapshot['bundle_sha256']:
        raise ValueError('Source Git bundle changed')
    return snapshot


def package_p5(artifact_path,comparison_directory,composite_directory,source_snapshot,reproduction_report,transfer_profile,destination):
    """No raw data or original initial reference coordinates are redistributed."""
    artifact=load_artifact(artifact_path)
    manifest=verify_residual_artifact(artifact)
    if manifest['status']!='PASS' or artifact.metadata['execution']['status']!='PASS':
        raise ValueError('Residual data generation and real upstream training must pass')
    if max(manifest['reconstruction_max_errors'].values())>1e-10:
        raise ValueError('Both-label reconstruction failed')
    for role in ['train','valid']:
        errors=manifest['roundtrip_max_errors'][role];tolerance=manifest['roundtrip_tolerance']
        if errors['energy_max_abs_eV']>tolerance['energy_eV'] or errors['force_max_abs_eV_per_A']>tolerance['force_eV_per_A']:
            raise ValueError('Residual serialization roundtrip failed')
    comparison_directory=Path(comparison_directory);composite_directory=Path(composite_directory)
    comparison=read_json(comparison_directory/'P5_MATCHED_COMPARISON.json')
    composite=read_json(composite_directory/'p5_composite_report.json')
    reproduction=read_json(reproduction_report)
    transfers=read_json(transfer_profile)
    protocol_path=composite_directory/'md_protocol.json'
    protocol=read_json(protocol_path)
    if comparison['status']!='PASS' or composite['status']!='PASS':
        raise ValueError('Actual full research comparison and composite verification must pass')
    for path,digest in comparison['evidence_sha256'].items():
        if sha256(path)!=digest:
            raise ValueError(f'Matched comparison evidence changed: {path}')
    artifact_hash=comparison['evidence_sha256'].get(str(Path(artifact_path).resolve()))
    if artifact_hash!=sha256(artifact_path):
        raise ValueError('Artifact is not the compared research student')
    if comparison['evidence_sha256'].get(str(protocol_path.resolve()))!=sha256(protocol_path):
        raise ValueError('MD protocol is not the compared research run')
    if comparison['evidence_sha256'].get(str((composite_directory/'p5_composite_report.json').resolve()))!=sha256(composite_directory/'p5_composite_report.json'):
        raise ValueError('Composite directory is not the compared research run')
    parent=read_json(manifest['parent_manifest'])
    for role in ['train','valid']:
        if manifest['splits'][role]!=parent['splits'][role]:
            raise ValueError('A smoke subset cannot satisfy the P5 research gate')
    if comparison['configurations']!=len(parent['splits']['valid']):
        raise ValueError('Comparison lacks the complete validation split')
    physics=manifest['residual'];evaluator=create_physics(physics['physics_config'])
    if composite['model_sha256']!=sha256(artifact.model_path) or composite['physics_fingerprint']!=physics['physics_fingerprint']:
        raise ValueError('Composite model or physics identity differs')
    if composite['manifest_sha256']!=sha256(artifact.metadata['config']['manifest']):
        raise ValueError('Composite residual manifest identity differs')
    if evaluator.fingerprint()!=physics['physics_fingerprint']:
        raise ValueError('Installed physics differs from residual-label physics')
    evaluator.close()
    probe=read_json(physics['physics_probe'])
    if (sha256(physics['physics_probe'])!=physics['physics_probe_sha256'] or probe['status']!='PASS'
        or probe['physics_fingerprint']!=physics['physics_fingerprint']):
        raise ValueError('Actual physical evaluator proof changed or failed')
    if composite['numerical']['status']!='PASS' or not composite['md']['gpu_force_inference']:
        raise ValueError('Real total-potential numerical and GPU MD evidence required')
    reload_errors=composite['numerical'].get('checkpoint_reload_errors')
    if not reload_errors or max(reload_errors['energy_eV'],reload_errors['force_max_abs_eV_per_A'])>reload_errors['tolerance']:
        raise ValueError('Actual checkpoint reload proof is missing or failed')
    if (reproduction['status']!='PASS' or reproduction['potential_class']!='EXPLICIT_RESIDUAL'
        or reproduction['model_sha256']!=sha256(artifact.model_path)
        or reproduction['physics_fingerprint']!=physics['physics_fingerprint']
        or reproduction['reference_predictions_sha256']!=sha256(composite_directory/'predictions.npz')
        or 'site-packages' not in Path(reproduction['package_import']).parts):
        raise ValueError('Independent installed-wheel total-potential reproduction is missing or mismatched')
    snapshot=checked_source_snapshot(source_snapshot,reproduction['source_module_sha256'])
    if (transfers['status']!='PASS' or transfers['model_sha256']!=sha256(artifact.model_path)
        or transfers['physics_fingerprint']!=physics['physics_fingerprint']
        or transfers['transfer_event_count']<1):
        raise ValueError('Real CPU/GPU transfer instrumentation is missing or mismatched')
    transfer_trace=Path(transfer_profile).parent/'cpu_cuda_trace.json'
    if sha256(transfer_trace)!=transfers['trace_sha256']:
        raise ValueError('CPU/CUDA transfer trace changed')
    passport={'status':'P5_REAL_RESIDUAL_PASS','application_validated':False,
        'classification':'EXPLICIT_RESIDUAL','equations':{
            'training':'Eres=Eref-Ephys; Fres=Fref-Fphys',
            'deployment':'Etotal=Ephys+Eres_MACE; Ftotal=Fphys+Fres_MACE'},
        'domain':{'elements':['H','O'],'total_charge_e':0,'PBC':[True,True,True],
            'state_range':'Frozen water corpus; source T/P/grouping unknown. Only short 300 K nominal NVE tested.',
            'exclusions':['charged systems','mixed PBC','reactive/transferability claims','NPT/pressure/stress']},
        'reference':parent['provenance'],'physics':physics,
        'model':{'sha256':sha256(artifact.model_path),'bytes':artifact.model_path.stat().st_size,
            'config':artifact.metadata['config'],'selection':artifact.metadata['checkpoint_selection'],
            'training_cost':artifact.metadata['execution'],
            'cuda_memory':artifact.metadata.get('cuda_memory')},
        'validation_ids':manifest['splits']['valid'],
        'total_reference_metrics':comparison['composite_total_metrics'],
        'residual_label_metrics':comparison['residual_label_metrics'],
        'numerical':composite['numerical'],'MD':{**composite['md'],
            'initial_cell_A':protocol['initial_cell_A'],'pbc':[True,True,True],
            'starting_configuration_id':protocol['starting_configuration_id'],
            'seed':protocol['seed'],
            'benchmark_limitation':'Single-run application timing; host load not controlled across old/new runs. P6 measures repeated controlled throughput.'},
        'transfer_profile':transfers,
        'sampling_uncertainty':'Single selection-set fit and short NVE; no independent property or model-seed uncertainty claimed',
        'properties':'NOT_VALIDATED; no RDF/diffusion/density/dielectric acceptance from P5',
        'limitations':['CPU D3 + CUDA student prototype; no fused GPU implementation',
            'Chosen D3 cutoff/CN smoothing does not duplicate historical CP2K isotropic long-range correction',
            'Residual is total reference minus this chosen baseline, not an exact dispersion-free DFT dataset',
            'Historically seen final holdout; no new final labels used',
            'No approved scientific property criteria; no production certification'],
        'licenses':{'MACE':'MIT','s-dftd3':'LGPL-3.0-or-later, external dependency',
            'reference_data_and_derived_weights':'Rights require review before redistribution; local research package only'},
        'source_commit':snapshot['git_commit'],'generated_utc':utc()}
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    (out/'POTENTIAL_PASSPORT.json').write_text(json.dumps(passport,indent=2)+'\n')
    (out/'model').mkdir();shutil.copyfile(artifact.model_path,out/'model'/artifact.model_path.name)
    shutil.copyfile(artifact_path,out/'model/artifact.json')
    shutil.copyfile(artifact.metadata['config']['manifest'],out/'residual_manifest.json')
    shutil.copyfile(manifest['parent_manifest'],out/'parent_manifest.json')
    shutil.copyfile(physics['physics_probe'],out/'p5_physics_probe.json')
    copy_training(artifact,out/'training')
    copy_files(comparison_directory,out/'comparison',['P5_MATCHED_COMPARISON.json','P5_MATCHED_COMPARISON.md','P5_VALIDATION_PER_FRAME.csv'])
    copy_files(composite_directory,out/'composite',['p5_composite_report.json','p5_numerical_report.json',
        'p5_component_timings.csv','predictions.npz','energies.csv','progress.jsonl'])
    (out/'composite/md_protocol.json').write_text(json.dumps(export_md_protocol(protocol,sha256(protocol_path)),indent=2)+'\n')
    from ase.io.trajectory import Trajectory
    with Trajectory(composite_directory/'trajectory.traj','r') as frames,Trajectory(out/'composite/trajectory.traj','w') as exported:
        for index in range(1,len(frames)):exported.write(frames[index])
    source=Path(snapshot['source'])
    for name,_ in snapshot['files']:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,target)
    shutil.copyfile(Path(source_snapshot).parent/'source.bundle',out/'source.bundle')
    shutil.copyfile(source_snapshot,out/'tested_source_snapshot.json')
    shutil.copyfile(Path(source_snapshot).parent/'tests.log',out/'tested_source_tests.log')
    shutil.copyfile(reproduction_report,out/'installed_wheel_reproduction.json')
    shutil.copyfile(transfer_profile,out/'p5_transfer_profile.json')
    shutil.copyfile(transfer_trace,out/'cpu_cuda_trace.json')
    shutil.copyfile(source/'docs/P5_REPRODUCE.md',out/'P5_REPRODUCE.md')
    summary=f'''# P5 research potential

P5 STATUS: P5_REAL_RESIDUAL_PASS. Application validation: NO.

Model SHA256: {sha256(artifact.model_path)}
Physics fingerprint: {physics['physics_fingerprint']}
Source checkpoint: {snapshot['git_commit']}

The total potential is native periodic D3(0) plus a local MACE residual.
Both energy and force labels were subtracted and the identical physical model
was restored at deployment. See POTENTIAL_PASSPORT.json for exact parameters,
reference method, total errors, numerical residuals, real MD timing and limits.

No improvement in accuracy/speed or experimental property validation is implied.
The original holdout is historically seen and was not newly evaluated here.
NPT/stress are unsupported. This local research bundle is not a public release.
Raw reference labels and the original initial coordinates are omitted.
Fetch/reproduce data, use the documented relocation tool, then compose the model;
the residual checkpoint alone must never be used as a total MD potential.
'''
    (out/'POTENTIAL_PASSPORT.md').write_text(summary)
    (out/'P5_FINAL_STATUS.md').write_text(summary)
    bundle_inventory(out)
    return {'status':'P5_REAL_RESIDUAL_PASS','directory':str(out),'application_validated':False}
