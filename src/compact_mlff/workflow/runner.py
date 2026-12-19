"""Reproducible evaluation of selected artifacts; holdout access is explicit."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from compact_mlff.backends.base import TrainedModelArtifact
from compact_mlff.data.energy_gauge import EnergyGauge
from compact_mlff.data.extxyz import read_records
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.metrics import error_metrics, force_errors_by_element
from compact_mlff.resources import utc


def load_artifact(path):
    a=json.loads(Path(path).read_text())
    artifact=TrainedModelArtifact(a['backend'],Path(a['model_path']),Path(a['run_dir']),a['metadata'])
    if artifact.backend not in {'mace','nep','qnep'}:raise ValueError('Unsupported artifact backend')
    if (artifact.metadata['execution']['status']!='PASS'
        or artifact.metadata['execution'].get('returncode')!=0):
        raise ValueError('Training did not pass')
    if not artifact.model_path.is_file(): raise ValueError('Model missing')
    return artifact


def records_for_role(manifest,backend,role):
    gauge=EnergyGauge(manifest['energy_gauge']['offset_eV_per_atom'],tuple(manifest['energy_gauge']['fitted_ids']))
    entry=manifest['files'][backend][role]
    if sha256(entry['path'])!=entry['sha256']: raise ValueError('Frozen dataset changed')
    return read_records(entry['path'],gauge,backend)


def seal_selection(artifact_path,output):
    """Freeze the chosen model and manifest before looking at final-test labels."""
    artifact=load_artifact(artifact_path)
    manifest_path=Path(artifact.metadata['config']['manifest'])
    manifest=json.loads(manifest_path.read_text())
    roles=[set(manifest['splits'][key]) for key in ['train','valid','test']]
    if any(a&b for i,a in enumerate(roles) for b in roles[i+1:]):
        raise ValueError('Split IDs overlap')
    if set(manifest['energy_gauge']['fitted_ids'])!=roles[0]:
        raise ValueError('Energy gauge was not fitted on precisely the training set')
    record={'selected_utc':utc(),'artifact':str(Path(artifact_path).resolve()),
            'model_sha256':sha256(artifact.model_path),'manifest_sha256':sha256(manifest_path),
            'backend':artifact.backend,'training_config':artifact.metadata['config'],
            'selection_rule':'Upstream validation-selected MACE checkpoint or predeclared final NEP generation',
            'final_holdout_used':False}
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as handle:
        json.dump(record,handle,indent=2);handle.write('\n')
    path.chmod(0o444)
    return record


def verify_selection(artifact_path,selection_path):
    artifact=load_artifact(artifact_path)
    if selection_path is None:
        raise ValueError('An immutable pre-holdout selection record is required')
    selection=json.loads(Path(selection_path).read_text())
    if (selection['artifact']!=str(Path(artifact_path).resolve())
        or selection['model_sha256']!=sha256(artifact.model_path)
        or selection['manifest_sha256']!=sha256(artifact.metadata['config']['manifest'])):
        raise ValueError('Selected model/manifest changed')
    return selection


def evaluate_artifact(artifact_path,output,role='valid',final=False,selection_path=None):
    if role=='test' and not final: raise ValueError('Final holdout evaluation requires explicit final=True after model selection')
    selection=verify_selection(artifact_path,selection_path) if role=='test' else None
    artifact=load_artifact(artifact_path)
    if artifact.metadata.get('residual'):
        raise ValueError('Residual student is not a total potential; use composed residual verification')
    manifest=json.loads(Path(artifact.metadata['config']['manifest']).read_text())
    backend='mace' if artifact.backend=='mace' else 'nep'
    records=records_for_role(manifest,backend,role)
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    if backend=='mace':
        from compact_mlff.backends.mace import MACEBackend
        adapter=MACEBackend()
    else:
        from compact_mlff.backends.nep import NEPBackend
        adapter=NEPBackend()
    prediction=adapter.predict(records,artifact)
    np.savez_compressed(out/'predictions.npz',ids=np.array([r.id for r in records]),
                        energy_eV=prediction.energies_eV,forces_eV_per_A=np.stack(prediction.forces_eV_per_A))
    metrics=error_metrics(records,prediction)
    report={'status':'PASS','role':role,'final_holdout':role=='test','artifact':str(Path(artifact_path).resolve()),
            'model_sha256':sha256(artifact.model_path),'manifest_sha256':sha256(artifact.metadata['config']['manifest']),
            'selection':selection,'evaluated_utc':utc(),
            'source_file':manifest['files'][backend][role],'metrics':metrics,
            'scope':manifest['scientific_scope'],'physical_validation':'NO_VALIDATED_PRODUCTION_POTENTIAL'}
    if role == 'valid':
        report['force_errors_by_element'] = force_errors_by_element(records, prediction.forces_eV_per_A)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
