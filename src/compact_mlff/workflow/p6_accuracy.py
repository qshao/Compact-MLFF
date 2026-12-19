"""Recheck saved total-potential validation predictions; no holdout or GPU access."""
import csv
import json
from pathlib import Path
import numpy as np
from compact_mlff.backends.base import Predictions
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.metrics import error_metrics
from compact_mlff.optimization.candidates import candidate_matrix
from compact_mlff.project import project_root
from compact_mlff.resources import utc
from compact_mlff.workflow.runner import records_for_role,load_artifact


def frame_bootstrap(reference,predictions,*,seed=20261115,repeats=2000):
    """Resample whole configurations, never individual correlated force entries."""
    if repeats<100:raise ValueError('Explicit finite bootstrap workload required')
    n=len(reference)
    if n<2:raise ValueError('At least two reference configurations required')
    # error_metrics also verifies dimensions and finiteness before resampling.
    metrics=error_metrics(reference,predictions)
    counts=np.asarray([len(r.atoms) for r in reference]);de=np.asarray(predictions.energies_eV)-np.asarray([r.energy_eV for r in reference])
    perframe=[]
    for r,f in zip(reference,predictions.forces_eV_per_A):
        error=np.asarray(f)-r.forces_eV_per_A
        norms=np.linalg.norm(error,axis=1)
        perframe.append([np.abs(error).sum(),np.square(error).sum(),norms.sum(),np.square(norms).sum()])
    perframe=np.asarray(perframe);rng=np.random.default_rng(seed)
    samples={key:{stat:[] for stat in ['MAE','RMSE']} for key in metrics if isinstance(metrics[key],dict)}
    for _ in range(repeats):
        ids=rng.integers(n,size=n);dn=de[ids];cn=counts[ids];force=perframe[ids].sum(axis=0)
        values={'energy_eV_per_configuration':(np.abs(dn).mean(),np.sqrt(np.square(dn).mean())),
                'energy_eV_per_atom':(np.abs(dn/cn).mean(),np.sqrt(np.square(dn/cn).mean())),
                'force_components_eV_per_A':(force[0]/(3*cn.sum()),np.sqrt(force[1]/(3*cn.sum()))),
                'force_vectors_eV_per_A':(force[2]/cn.sum(),np.sqrt(force[3]/cn.sum()))}
        for name,values_ in values.items():
            for stat,value in zip(['MAE','RMSE'],values_):samples[name][stat].append(float(value))
    intervals={name:{stat:np.quantile(values,[.025,.975]).tolist() for stat,values in stats.items()} for name,stats in samples.items()}
    return {'seed':seed,'replicates':repeats,'resampling_unit':'whole validation configuration',
        'CI95_percentile':intervals,
        'scope':'Conditional frame bootstrap on selection-set predictions. Source trajectory grouping/independence unknown; not independent test, seed variability, or generalization uncertainty.'}


def validation_paths(cid):
    stems={'C0':'research_mace','C1':'research_nep','C2':'research_maceles','C3':'research_qnep'}
    if cid in stems:
        directory=project_root()/f'runs/{stems[cid]}_verified_001_validation'
        return directory/'evaluation.json',directory/'predictions.npz'
    directory=project_root()/('runs/p5/composite_research_small_verified_001' if cid=='C4' else 'runs/p6/residual_tiny_verified_001')
    return directory/'p5_composite_report.json',directory/'predictions.npz'


def checked_total_metrics(candidate,p,reference):
    report_path,prediction_path=validation_paths(candidate['candidate_id'])
    report=json.loads(report_path.read_text())
    if report['status']!='PASS' or report['model_sha256']!=candidate['model_sha256']:
        raise ValueError('Passing evaluation bound to the exact registered checkpoint required')
    explicit=candidate['classification']=='EXPLICIT_RESIDUAL'
    if explicit:
        if report['physics_fingerprint']!=candidate['physics_fingerprint'] or report['parent_manifest_sha256']!=p['reference']['parent_manifest_sha256']:
            raise ValueError('Total residual evaluation changed physical baseline or original reference')
        if report['manifest_sha256']!=p['reference']['residual_manifest_sha256']:raise ValueError('Residual data changed')
        stored=report['total_reference_metrics']
    else:
        if report['role']!='valid' or report['final_holdout'] or report['manifest_sha256']!=p['reference']['parent_manifest_sha256']:
            raise ValueError('Evaluation must use the unchanged validation role')
        stored=report['metrics']
    with np.load(prediction_path,allow_pickle=False) as data:
        if data['ids'].tolist()!=[r.id for r in reference]:raise ValueError('Saved predictions differ from frozen validation IDs/order')
        predictions=Predictions(data['energy_eV'].copy(),list(data['forces_eV_per_A'].copy()))
    actual=error_metrics(reference,predictions)
    for name,stats in actual.items():
        if isinstance(stats,dict):
            for metric,value in stats.items():
                if not np.isclose(value,stored[name][metric],rtol=1e-8,atol=1e-10):raise ValueError('Saved total metrics do not reproduce from predictions')
        elif stats!=stored[name]:raise ValueError('Evaluation sample counts differ')
    evidence={'evaluation':str(report_path),'evaluation_sha256':sha256(report_path),
              'predictions':str(prediction_path),'predictions_sha256':sha256(prediction_path)}
    return actual,frame_bootstrap(reference,predictions),evidence


def write_csv(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def sampled_training_memory(execution):
    progress=Path(execution.get('cwd','__UNAVAILABLE__'))/'execution/progress.jsonl'
    values=[]
    if progress.is_file():
        for line in progress.read_text().splitlines():
            record=json.loads(line)
            for gpu in record.get('gpu_csv','').splitlines():
                fields=[field.strip() for field in gpu.split(',')]
                if len(fields)==4 and fields[0]=='0':values.append(float(fields[2]))
    return {'sampled_GPU0_peak_memory_MiB':max(values) if values else None,
            'memory_samples':len(values),'memory_scope':'Whole GPU0 sampled nvidia-smi memory; discrete observations, not exact peak or per-process allocator memory'}


def accuracy_report(p,directory,command):
    root=project_root();out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    freeze=json.loads((root/'reports/p6/PROTOCOL_FREEZE.json').read_text())
    candidates=candidate_matrix(p,freeze['candidate_inventory_frozen_copy'],root/'runs/p6/residual_tiny_training_001/artifact.json')
    parent=json.loads(Path(p['reference']['parent_manifest']).read_text())
    if sha256(p['reference']['parent_manifest'])!=p['reference']['parent_manifest_sha256']:raise ValueError('Reference manifest changed')
    reference=records_for_role(parent,'mace','valid')
    if len(reference)!=p['reference']['valid_count'] or [r.id for r in reference]!=parent['splits']['valid']:
        raise ValueError('Full unchanged validation role required')
    report={'status':'PARTIAL','generated_utc':utc(),'command':command,'protocol':p,
        'source_sha256':sha256(__file__),'candidates':[],'final_holdout':'Not parsed or evaluated',
        'scope':'Selection-set total reference errors, not independent scientific confirmation'}
    rows=[];training=[]
    for candidate in candidates:
        cid=candidate['candidate_id'];base={'candidate_id':cid,'classification':candidate['classification'],
            'model_sha256':candidate.get('model_sha256'),'protocol_sha256':freeze['protocol_sha256'],'generating_command':command}
        paths=validation_paths(cid)
        if not candidate['runnable'] or not all(x.is_file() for x in paths):
            rows.append({**base,'status':'PENDING_ACTUAL_EVALUATION'});report['candidates'].append({**base,'status':'PENDING_ACTUAL_EVALUATION'})
            training.append({**base,'status':'TRAINING_OR_EVALUATION_PENDING',
                'model_bytes':candidate.get('model_bytes'),'training_config_json':json.dumps(candidate.get('training_config',{}),sort_keys=True)})
            continue
        metrics,uncertainty,evidence=checked_total_metrics(candidate,p,reference)
        record={**base,'status':'TOTAL_REFERENCE_RECHECKED','metrics':metrics,'uncertainty':uncertainty,'evidence':evidence}
        report['candidates'].append(record)
        row={**base,'status':record['status'],'configurations':metrics['configurations'],'atoms':metrics['atoms'],'force_components':metrics['force_components']}
        for name,stats in metrics.items():
            if not isinstance(stats,dict):continue
            for stat,value in stats.items():
                prefix=f'{name}_{stat}';row[prefix]=value
                row[prefix+'_CI95_low'],row[prefix+'_CI95_high']=uncertainty['CI95_percentile'][name][stat]
        row.update(evidence);row['uncertainty_scope']=uncertainty['scope'];rows.append(row)
        artifact=load_artifact(candidate['artifact']);m=artifact.metadata;config=m['config']
        execution=m.get('execution',{});selection=m.get('checkpoint_selection',{})
        training.append({**base,'artifact':candidate['artifact'],'artifact_sha256':candidate['artifact_sha256'],
            'model_bytes':candidate['model_bytes'],'seed':config['seed'],'cutoff_A':config['cutoff_A'],
            'channels':config.get('channels'),'neurons':config.get('neurons'),'maximum_epochs':config.get('epochs'),
            'generations':config.get('generations'),'selected_epoch':selection.get('epoch'),
            'selection_rule':selection.get('rule','Native final saved model; see preserved training record'),
            'training_wall_s':execution.get('elapsed_s'),'training_status':execution.get('status'),
            'torch_peak_allocated_bytes':m.get('cuda_memory',{}).get('peak_allocated_bytes'),
            'training_atoms_role':'1270train /158validation; historical160test not newly used',
            'GPU':'NVIDIA RTX A6000; see immutable execution and environment evidence',
            'physics_fingerprint':candidate.get('physics_fingerprint'),'training_config_json':json.dumps(config,sort_keys=True),
            **sampled_training_memory(execution)})
    if all(row['status']=='TOTAL_REFERENCE_RECHECKED' for row in rows):report['status']='TOTAL_REFERENCE_RECHECKED'
    (out/'accuracy_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    write_csv(out/'TOTAL_REFERENCE_METRICS.csv',rows);write_csv(out/'TRAINING_SUMMARY.csv',training)
    return report
