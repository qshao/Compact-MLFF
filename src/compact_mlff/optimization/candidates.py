"""Bind each P6 candidate to a real immutable checkpoint and physical class."""
import json
from pathlib import Path
from compact_mlff.data.split import sha256
from compact_mlff.residual.composite import verify_residual_artifact
from compact_mlff.workflow.runner import load_artifact


def inspect_candidate(definition,protocol,artifact_path=None):
    item=dict(definition);path=artifact_path or item.get('artifact')
    if not path or not Path(path).is_file():
        return {**item,'status':'CHECKPOINT_PENDING','runnable':False,'artifact':None}
    artifact=load_artifact(path);meta=artifact.metadata
    if not artifact.model_path.is_file():raise ValueError('Candidate model file missing')
    actual=sha256(artifact.model_path)
    if item.get('model_sha256') and item['model_sha256']!=actual:
        raise ValueError('Candidate checkpoint changed')
    if item.get('artifact_sha256') and item['artifact_sha256']!=sha256(path):
        raise ValueError('Candidate artifact metadata changed')
    explicit=bool(meta.get('residual'))
    native=(artifact.backend=='qnep' or meta.get('model_family')=='mace_les' or meta['config'].get('architecture')=='MACELES')
    classification='EXPLICIT_RESIDUAL' if explicit else 'NATIVE_LONG_RANGE' if native else 'LOCAL_ML'
    if classification!=item['classification']:
        raise ValueError('Candidate physical classification differs from frozen design')
    if explicit:
        manifest=verify_residual_artifact(artifact)
        if sha256(meta['config']['manifest'])!=protocol['reference']['residual_manifest_sha256']:
            raise ValueError('Residual candidate changed data budget or physics')
        for role in ['train','valid']:
            if len(manifest['splits'][role])!=protocol['reference'][role+'_count']:
                raise ValueError('Research candidate is a smoke subset')
        expected_channels=32 if item['candidate_id']=='C4' else 16
        if meta['config']['channels']!=expected_channels:
            raise ValueError('Residual candidate capacity differs from frozen design')
    elif sha256(meta['config']['manifest'])!=protocol['reference']['parent_manifest_sha256']:
        raise ValueError('Total-reference candidate changed reference method/split')
    return {**item,'artifact':str(Path(path).resolve()),'artifact_sha256':sha256(path),
        'model_path':str(artifact.model_path),'model_sha256':actual,'model_bytes':artifact.model_path.stat().st_size,
        'status':'CHECKPOINT_VERIFIED','runnable':True,'backend':artifact.backend,
        'classification':classification,'training_config':meta['config'],
        'physics_fingerprint':meta.get('residual',{}).get('physics_fingerprint'),
        'scientific_eligibility':'UNDETERMINED'}


def candidate_matrix(protocol,frozen_inventory,c5_artifact=None):
    definitions=json.loads(Path(frozen_inventory).read_text())['candidates']
    if [x['candidate_id'] for x in definitions]!=protocol['candidates']['requested']:
        raise ValueError('Candidate list differs from frozen protocol')
    return [inspect_candidate(item,protocol,c5_artifact if item['candidate_id']=='C5' else None) for item in definitions]
