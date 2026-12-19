"""Local research handoff, gated on actual matrix and installed-wheel evidence."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from compact_mlff.data.split import sha256
from compact_mlff.optimization.candidates import candidate_matrix
from compact_mlff.optimization.eligibility import qualify
from compact_mlff.optimization.protocol import load_protocol
from compact_mlff.project import project_root
from compact_mlff.resources import utc
from .bundle import bundle_inventory,copy_files,copy_training
from .p5_package import checked_source_snapshot
from .runner import load_artifact


def copy_dynamics_evidence(source,target):
    """Preserve every restart segment's logs, without exporting coordinates."""
    source,target=Path(source).resolve(),Path(target)
    seen=set();cutoff=None
    while True:
        if source in seen:raise ValueError('Cyclic MD restart provenance')
        seen.add(source)
        status_path=source/'run_status.json'
        record=json.loads(status_path.read_text())
        copy_files(source,target,['run_status.json','nve_stability.json','thermo.csv',
                                  'water_rdf.json','run.in','progress.jsonl'])
        (target/'SEGMENT_PROVENANCE.json').write_text(json.dumps({
            'source_directory':str(source),'source_status_sha256':sha256(status_path),
            'keep_samples_through_step':cutoff,
            'sample_policy':'Parent samples beyond the child start_step are discarded; all coordinate trajectories/checkpoint states omitted.'},indent=2)+'\n')
        if not record.get('resume_source'):break
        cutoff=record['start_step'];source=Path(record['resume_source']).resolve()
        target=target/'prior_segment'


def require_completed_matrix(matrix,selection,p):
    if matrix['status']!='MEASUREMENTS_COMPLETE':raise ValueError('Actual full matrix is incomplete')
    rows=selection['all_candidates']
    if [row['candidate_id'] for row in rows]!=p['candidates']['requested']:
        raise ValueError('Full requested candidate inventory required')
    for row in rows:
        expected=qualify(row,p['scientific_criteria'])
        if (row['eligibility'],row['scientific_eligibility'])!=(expected['eligibility'],expected['scientific_eligibility']):
            raise ValueError('Reported qualification does not reproduce')
        if row['eligibility'].startswith('REJECT'):
            if not row.get('reason'):raise ValueError('Rejected candidates need actual reasons')
            continue
        if row['eligibility'] not in ['ELIGIBLE_ENGINEERING_ONLY','ELIGIBLE_SCIENTIFIC']:
            raise ValueError('Unfinished candidates cannot satisfy the full handoff')
        if row['md_status']!='NVT_STABLE' or not row.get('benchmark_measured') or row.get('benchmark_repeats',0)<3:
            raise ValueError('Full NVT and actual repeated timing required')
        if row.get('property_status') not in ['EXPLORATORY_PROPERTY_ONLY','PROPERTY_VALIDATED']:
            raise ValueError('Actual structural sampling is incomplete')


def checked_reproductions(directory,candidates):
    proofs={};modules=None
    for candidate in candidates:
        if not candidate['runnable']:raise ValueError('Actual research checkpoint required for reproduction')
        path=Path(directory)/(candidate['candidate_id']+'.json');report=json.loads(path.read_text())
        if (report['status']!='PASS' or report['model_sha256']!=candidate['model_sha256'] or report['samples']<5
            or report['physics_fingerprint']!=candidate.get('physics_fingerprint') or report['role']!='validation'):
            raise ValueError('Each exact total potential needs actual five-frame installed-wheel reproduction')
        origin=Path(report['package_import']).resolve()
        if 'site-packages' not in origin.parts:raise ValueError('Reproduction must import independently installed wheel, not source checkout')
        for name,digest in report['source_module_sha256'].items():
            if sha256(origin.parent/name)!=digest:raise ValueError('Installed-wheel reproduction files changed')
        if modules is None:modules=report['source_module_sha256']
        elif modules!=report['source_module_sha256']:raise ValueError('Reproduction environments used different source modules')
        proofs[candidate['candidate_id']]={'path':str(path),'sha256':sha256(path)}
    return proofs,modules


def package_p6(protocol_path,matrix_directory,report_directory,source_snapshot,reproductions,destination):
    root=project_root();p=load_protocol(protocol_path);matrix_directory=Path(matrix_directory);reports=Path(report_directory)
    matrix_path=matrix_directory/'matrix_status.json';selection_path=reports/'MODEL_SELECTION.json'
    matrix=json.loads(matrix_path.read_text());selection=json.loads(selection_path.read_text())
    require_completed_matrix(matrix,selection,p)
    freeze=json.loads((root/'reports/p6/PROTOCOL_FREEZE.json').read_text())
    if matrix['protocol']!=p or selection['protocol_sha256']!=freeze['protocol_sha256']:
        raise ValueError('Package measurement protocol differs from frozen comparison')
    candidates=candidate_matrix(p,freeze['candidate_inventory_frozen_copy'],root/'runs/p6/residual_tiny_training_001/artifact.json')
    proofs,modules=checked_reproductions(reproductions,candidates)
    snapshot=checked_source_snapshot(Path(source_snapshot),modules)
    current_modules={str(path.relative_to(root/'src/compact_mlff')):sha256(path)
                     for path in (root/'src/compact_mlff').rglob('*.py')}
    if modules!=current_modules:raise ValueError('Installed/tested source is stale relative to current executed P6 implementation')
    names={name for name,_ in snapshot['files']}
    if not {'src/compact_mlff/workflow/p6_package.py','src/compact_mlff/workflow/p6_reports.py',
            'src/compact_mlff/evaluation/water_dynamics.py','src/compact_mlff/evaluation/p6_benchmark.py'}<=names:
        raise ValueError('Tested source does not contain completed P6 implementation')
    if p['domain'].get('initial_geometry_preparation') and 'src/compact_mlff/evaluation/water_initialization.py' not in names:
        raise ValueError('Prepared-coordinate protocol initializer missing from tested source')
    for evidence in selection['evidence']:
        if sha256(evidence['path'])!=evidence['sha256']:raise ValueError('Matrix evidence changed before packaging')
    index_path=reports/'potential_passports/INDEX.json';index=json.loads(index_path.read_text())
    if index['pending'] or index['selection_sha256']!=sha256(selection_path):raise ValueError('Current complete candidate passports required')
    for item in index['passports']:
        if sha256(reports/'potential_passports'/item['file'])!=item['sha256']:raise ValueError('Passport changed')
    required=['MODEL_SELECTION.json','MODEL_SELECTION.md','CANDIDATE_MATRIX.csv','CANDIDATE_CAPABILITIES.json','NUMERICAL_QUALIFICATION.csv','MD_STABILITY.csv',
              'WATER_RDF_WITH_UNCERTAINTY.csv','PERFORMANCE_BENCHMARK.csv','PARETO_CANDIDATES.csv']
    if not all((reports/name).is_file() for name in required):raise ValueError('Required measured reports missing')
    if any(row.get('benchmark_measured') for row in selection['all_candidates']) and not (reports/'PARETO_FIGURE.png').is_file():
        raise ValueError('Measured accuracy/cost plot missing')
    static=['P6_PREFLIGHT.md','P6_SCIENTIFIC_PROTOCOL.md','P6_REPRODUCE.md','P6_FINAL_STATUS.md']
    if not all((root/'reports/p6'/name).is_file() for name in static):raise ValueError('Final reviewed status/reproduction reports missing')
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    shutil.copytree(reports/'potential_passports',out/'potential_passports')
    copy_files(reports,out/'reports',required+['PARETO_FIGURE.png','MATRIX_EXECUTION_AT_REPORT.json'])
    copy_files(reports/'accuracy',out/'reports',['TRAINING_SUMMARY.csv','TOTAL_REFERENCE_METRICS.csv','accuracy_report.json'])
    copy_files(root/'reports/p6',out/'reports',static+['INITIAL_STATE_DIAGNOSTIC.json','INITIAL_STATE_DIAGNOSTIC.md','P6_TRAINING_REPORT.json'])
    locks=out/'config_and_environment_locks';locks.mkdir()
    shutil.copy2(protocol_path,locks/'p6_water_protocol.yaml');shutil.copy2(root/'reports/p6/PROTOCOL_FREEZE.json',locks/'PROTOCOL_FREEZE.json')
    shutil.copytree(root/'reports/p6/frozen',locks/'frozen')
    for name in ['requirements.portable.lock','requirements.les.lock','requirements.physics.lock','requirements.references.lock',
                 'build-constraints.lock','UPSTREAM_LOCK.md']:
        shutil.copy2(root/name,locks/name)
    copy_files(root/'runs/p0',locks,['environment_report.json','requirements.lock.txt','capabilities.json'])
    shutil.copy2(matrix_path,out/'matrix_status.json')
    eligible=out/'eligible_model_artifacts';eligible.mkdir()
    (eligible/'README.md').write_text('Scientific selection: '+selection['scientific_selection']+'. Only scientifically qualified models belong here. Engineering candidates are under research_candidates.\n')
    records={row['candidate_id']:row for row in selection['all_candidates']}
    for candidate in candidates:
        cid=candidate['candidate_id'];artifact=load_artifact(candidate['artifact']);row=records[cid]
        if sha256(artifact.model_path)!=candidate['model_sha256'] or row['model_sha256']!=candidate['model_sha256']:
            raise ValueError('Packaged checkpoint differs from compared model')
        target=(eligible if row['eligibility']=='ELIGIBLE_SCIENTIFIC' else out/'research_candidates')/cid
        target.mkdir(parents=True)
        shutil.copy2(artifact.model_path,target/artifact.model_path.name);shutil.copy2(candidate['artifact'],target/'artifact.json')
        # A selected export may live outside its original training directory.
        training_source=Path(artifact.metadata['execution']['cwd'])
        copy_training(replace(artifact,run_dir=training_source),target/'training')
        shutil.copy2(proofs[cid]['path'],target/'installed_wheel_reproduction.json')
        for phase in ['nve','nvt']:
            source=matrix_directory/f'{cid}_{phase}'
            if source.is_dir():copy_dynamics_evidence(source,target/phase)
        source=matrix_directory/f'{cid}_benchmark'
        if source.is_dir():
            copy_files(source,target/'benchmark',['benchmark.json'])
            for count in p['benchmark']['atom_counts']:
                profile=source/str(count)/'transfer_profile'
                if candidate['classification']=='EXPLICIT_RESIDUAL' and row.get('benchmark_measured') and not profile.is_dir():
                    raise ValueError('Composite model/box actual transfer profile missing')
                if profile.is_dir():
                    detail=json.loads((profile/'transfer_profile.json').read_text())
                    measured=json.loads((source/'benchmark.json').read_text())
                    box=next(r for r in measured['measurements'] if r['atoms']==count)
                    if (detail['status']!='PASS' or detail['model_sha256']!=candidate['model_sha256']
                        or detail['physics_fingerprint']!=candidate['physics_fingerprint'] or detail['atoms']!=count
                        or sha256(profile/'transfer_profile.json')!=box['components']['transfer_profile']['sha256']
                        or sha256(profile/'cpu_cuda_trace.json')!=detail['trace_sha256']):
                        raise ValueError('Actual composite transfer trace changed')
                    shutil.copytree(profile,target/'benchmark'/str(count)/'transfer_profile')
        if artifact.metadata.get('residual'):
            residual=artifact.metadata['residual']
            shutil.copy2(residual['physics_config'],target/'physics_config.yaml')
            shutil.copy2(artifact.metadata['config']['manifest'],target/'residual_manifest.json')
    source=Path(snapshot['source'])
    for name,_ in snapshot['files']:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,target)
    shutil.copy2(Path(source_snapshot).parent/'source.bundle',out/'source.bundle')
    shutil.copy2(source_snapshot,out/'tested_source_snapshot.json')
    shutil.copy2(Path(source_snapshot).parent/'tests.log',out/'tested_source_tests.log')
    metadata={'status':'LOCAL_RESEARCH_PACKAGE_CREATED','generated_utc':utc(),'protocol_sha256':freeze['protocol_sha256'],
        'source_commit':snapshot['git_commit'],'scientific_selection':selection['scientific_selection'],
        'application_validated':bool(selection.get('application_validated',False)),
        'matrix_status_sha256':sha256(matrix_path),'selection_sha256':sha256(selection_path),'reproductions':proofs,
        'installation_scope':'Independently installed project wheel; pinned scientific dependencies may be shared explicitly. Not a clean ML/CUDA reinstall.',
        'data_policy':'No original DFT geometries/labels or starting atomic coordinates, trajectory/checkpoint positions, dependencies or native binaries copied. Local research bundle, no remote publication.',
        'relocation':'Artifacts retain provenance paths. Reacquire/provide the exact hashed reference data and follow P6_REPRODUCE.md; residual students require their identical physical baseline.'}
    (out/'PACKAGE_STATUS.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'README.md').write_text('# P6 local research handoff\n\nScientific selection: '+selection['scientific_selection']+'.\n\nRead reports/P6_FINAL_STATUS.md, reports/P6_REPRODUCE.md and the candidate passports. Engineering measurements do not certify production use. Source, dependency locks, model checkpoints, measured report provenance and installed-wheel checks are preserved. Original reference data and generated coordinate trajectories are omitted. Nothing was published.\n')
    bundle_inventory(out)
    return metadata
