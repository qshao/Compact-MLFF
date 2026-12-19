"""Check saved scientific evidence before assigning research release gates."""
import json
from pathlib import Path
import numpy as np
from compact_mlff.backends.base import Predictions,assert_training_inputs
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.metrics import error_metrics
from compact_mlff.evaluation.md import summarize_md
from .runner import load_artifact,records_for_role

_REQUIRED_SYMMETRIES={'translation','rotation_positions_and_cell','equivalent_atom_permutation',
                      'periodic_image_shift','periodic_wrapping','periodic_replication_2x2x2'}


def audit_numerical(report):
    problems=[]
    cases=report.get('symmetries',{})
    if not _REQUIRED_SYMMETRIES.issubset(cases): problems.append('Missing required symmetry/replication checks')
    tolerance=report.get('symmetry_tolerances',{})
    for name,row in cases.items():
        for key,tol_key in [('energy_abs_eV','energy_eV'),('force_max_abs_eV_per_A','force_eV_per_A')]:
            value=row.get(key,np.nan);limit=tolerance.get(tol_key,np.nan)
            if not np.isfinite(value) or not np.isfinite(limit) or limit<=0 or value>limit:
                problems.append(f'Numerical {name} exceeds/misses {tol_key} tolerance')
    differences=report.get('finite_difference',[])
    components=report.get('finite_difference_components',[])
    if len(differences)<3 or len(set(components))<12: problems.append('Insufficient finite-difference sampling')
    limit=report.get('finite_difference_tolerance_eV_per_A',np.nan)
    passing=0
    for row in differences:
        residuals=np.asarray(row.get('residuals',[]))
        if residuals.size==0 or len(residuals)!=len(components) or not np.isfinite(residuals).all():
            problems.append('Missing/nonfinite finite-difference residuals');continue
        actual=float(np.max(np.abs(residuals)))
        if not np.isclose(actual,row.get('max_abs_eV_per_A',np.nan),atol=1e-12,rtol=1e-10):
            problems.append('Finite-difference summary disagrees with residuals')
        if np.isfinite(limit) and limit>0 and actual<=limit: passing+=1
    if passing<2: problems.append('Forces do not pass at two finite-difference displacements')
    if report.get('status')!='PASS' or not report.get('finite_difference_pass'):
        problems.append('Numerical check failed')
    return problems


def audit_md(report,path):
    problems=[];directory=Path(path).parent
    if report.get('status')!='PASS' or not report.get('gpu_force_inference') or not report.get('gpu_device'):
        problems.append('Missing successful GPU-force MD evidence')
    if report.get('thermostat') is not None: problems.append('Thermostat present during NVE')
    if report.get('trajectory_stride')!=1: problems.append('Every-step trajectory safety evidence required')
    if report.get('minimum_distance_A',0)<.35: problems.append('MD overlaps')
    if report.get('steps_per_s',0)<=0: problems.append('MD timing unavailable')
    trajectory=directory/('trajectory.traj' if report.get('backend')=='mace' else 'trajectory.xyz')
    if not trajectory.is_file() or trajectory.stat().st_size==0: problems.append('MD trajectory missing')
    if report.get('backend')=='mace':
        trace=np.loadtxt(directory/'energies.csv',delimiter=',',skiprows=1,ndmin=2)
        times,potential,kinetic=trace[:,1],trace[:,2],trace[:,3]
    else:
        trace=np.loadtxt(directory/'thermo.out',ndmin=2)
        times=np.arange(1,len(trace)+1)*report['timestep_fs'];potential,kinetic=trace[:,2],trace[:,1]
        stdout=(directory/'execution/stdout.log').read_text()
        if 'number of GPUs = 1' not in stdout: problems.append('Native GPU execution not confirmed')
    if not np.isfinite(trace).all(): problems.append('Nonfinite MD trace')
    natoms=report.get('atom_count')
    if not natoms or len(trace)<2:
        problems.append('Missing MD atom/sample counts')
    else:
        measured=summarize_md(times,potential,kinetic,natoms)
        for key in ['drift_eV_per_atom_per_ps','max_total_energy_excursion_eV_per_atom']:
            if not np.isclose(measured[key],report.get(key,np.nan),rtol=1e-8,atol=1e-10):
                problems.append(f'MD {key} disagrees with trace')
    rdf=directory/'rdf_smoke.json'
    if not rdf.is_file(): problems.append('RDF diagnostics missing')
    else:
        r=json.loads(rdf.read_text())
        if r.get('equilibration_steps')!=0 or r.get('physical_validation') is not False:
            problems.append('RDF sampling/validation scope not explicit')
        for species in ['OO','OH','HH']:
            if not np.isfinite(r.get(species,{}).get('g',[np.nan])).all(): problems.append(f'Invalid {species} RDF')
    return problems


def audit_candidate(evidence):
    problems=[];required=['artifact','evaluation','numerical','md','benchmark']
    for key in required:
        if key not in evidence or not Path(evidence[key]).is_file(): problems.append(f'Missing {key} evidence')
    result={'pass':False,'problems':problems}
    if 'artifact' not in evidence or not Path(evidence['artifact']).is_file():return result
    try:
        artifact=load_artifact(evidence['artifact']);digest=sha256(artifact.model_path)
        manifest_path=artifact.metadata['config']['manifest']
        manifest=json.loads(Path(manifest_path).read_text())
        backend='mace' if artifact.backend=='mace' else 'nep'
        result.update(backend=artifact.backend,model_sha256=digest,manifest_sha256=sha256(manifest_path),
                      model_path=str(artifact.model_path),manifest_path=str(Path(manifest_path).resolve()))
        result['model_family']=artifact.metadata.get('model_family',artifact.backend)
        if problems:return result
        reports={key:json.loads(Path(evidence[key]).read_text()) for key in required if key!='artifact'}
        for key,report in reports.items():
            if report.get('model_sha256')!=digest:problems.append(f'{key}: model hash mismatch')
        files=manifest['files'][backend]
        assert_training_inputs(manifest,backend,[files[k]['path'] for k in ['train','valid']])
        for role in ['train','valid']:
            if artifact.metadata.get('training_inputs',{}).get(role,{}).get('sha256')!=files[role]['sha256']:
                problems.append('Training inputs differ from frozen manifest')
        if backend=='nep':
            for name,role in [('train.xyz','train'),('test.xyz','valid')]:
                if sha256(artifact.run_dir/name)!=files[role]['sha256']:problems.append(f'NEP {name} is not {role}')
        else:
            command=artifact.metadata['execution']['command']
            if '--test_file' in command:problems.append('MACE training uses --test_file')
            for flag,role in [('--train_file','train'),('--valid_file','valid')]:
                if flag not in command or Path(command[command.index(flag)+1]).resolve()!=Path(files[role]['path']).resolve():
                    problems.append(f'MACE {flag} mismatch')
        evaluation=reports['evaluation']
        if evaluation.get('manifest_sha256')!=sha256(manifest_path):problems.append('Evaluation manifest mismatch')
        if evaluation.get('role')!='test' or not evaluation.get('final_holdout'):problems.append('Not final-holdout evaluation')
        selection=evaluation.get('selection') or {}
        if (selection.get('model_sha256')!=digest or selection.get('manifest_sha256')!=sha256(manifest_path)
            or selection.get('final_holdout_used') is not False
            or selection.get('selected_utc','z')>=evaluation.get('evaluated_utc','')):
            problems.append('Missing valid pre-holdout model-selection seal')
        if evaluation.get('status')!='PASS':problems.append('Evaluation not successful')
        # Never inspect final labels to audit a validation-only or unsealed run.
        if (evaluation.get('role')!='test' or not evaluation.get('final_holdout')
            or selection.get('model_sha256')!=digest or not selection.get('selected_utc')):
            return result
        data=np.load(Path(evidence['evaluation']).parent/'predictions.npz',allow_pickle=False)
        references=records_for_role(manifest,backend,'test')
        if data['ids'].tolist()!=[r.id for r in references]:problems.append('Holdout prediction order/IDs mismatch')
        measured=error_metrics(references,Predictions(data['energy_eV'],list(data['forces_eV_per_A'])))
        reported=evaluation.get('metrics',{})
        for key,value in measured.items():
            if isinstance(value,dict):
                for metric,v in value.items():
                    if not np.isclose(v,reported.get(key,{}).get(metric,np.nan),rtol=1e-10,atol=1e-12):
                        problems.append(f'Reported {key}/{metric} differs from saved predictions')
            elif reported.get(key)!=value:problems.append(f'Evaluation {key} count mismatch')
        result['metrics']=measured
        problems.extend(audit_numerical(reports['numerical']))
        if reports['numerical'].get('manifest_sha256')!=sha256(manifest_path):problems.append('Numerical manifest mismatch')
        problems.extend(audit_md(reports['md'],evidence['md']));result['md']=reports['md']
        if artifact.backend=='qnep':
            from compact_mlff.backends.nep import verify_nep_header
            verify_nep_header(artifact.model_path,True)
            neutrality=reports['numerical'].get('neutrality',{})
            if (not np.isfinite(neutrality.get('absolute_residual_e',np.nan))
                or neutrality.get('absolute_residual_e',np.inf)>neutrality.get('tolerance_e',0)):
                problems.append('Missing/failed numerical charge-neutrality check')
            md_neutrality=reports['md'].get('neutrality') or {}
            if (not md_neutrality.get('all_within_recorded_tolerance')
                or md_neutrality.get('samples')!=reports['md'].get('samples')):
                problems.append('Missing per-step MD charge-neutrality evidence')
        benchmark=reports['benchmark'];calculator=benchmark.get('calculator',{})
        if len(benchmark.get('md_repeats',[]))<3 or len(calculator.get('repeats',[]))<3:
            problems.append('At least three repeated calculator and MD measurements required')
        if calculator.get('warmup_calls',0)<1 or benchmark.get('warmup_steps',0)<1:problems.append('Warmup evidence missing')
        for row in benchmark.get('md_repeats',[]):
            if row.get('model_sha256')!=digest or row.get('status')!='PASS' or row.get('steps_per_s',0)<=0:
                problems.append('Invalid repeated GPU MD measurement')
        result['pass']=not problems
    except (ValueError,KeyError,OSError,TypeError,IndexError,RuntimeError) as exc:
        problems.append(f'Invalid evidence: {exc}')
    return result
