"""Small shared typed artifact contract and split integrity checks."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np
from compact_mlff.data.split import sha256, enforce_firewall

class UnsupportedFeature(RuntimeError):
    pass

@dataclass
class CapabilityReport:
    backend: str
    available: bool
    version: str
    details: dict

@dataclass
class BackendDataPaths:
    train: Path
    valid: Path
    holdout: Path | None

@dataclass
class TrainedModelArtifact:
    backend: str
    model_path: Path
    run_dir: Path
    metadata: dict

@dataclass
class Predictions:
    energies_eV: np.ndarray
    forces_eV_per_A: list[np.ndarray]

@dataclass
class MDJob:
    backend: str
    directory: Path
    protocol: dict
    artifact: TrainedModelArtifact
    system: object

@dataclass
class MDReport:
    status: str
    artifacts: dict
    metrics: dict

class Backend(Protocol):
    def check_environment(self) -> CapabilityReport: ...
    def prepare_data(self, canonical_manifest: dict, split: str) -> BackendDataPaths: ...
    def train(self, config: dict, run_dir: Path) -> TrainedModelArtifact: ...
    def predict(self, configurations, artifact: TrainedModelArtifact) -> Predictions: ...
    def prepare_md(self, artifact, system, protocol) -> MDJob: ...
    def run_md(self, md_job, execution_policy) -> MDReport: ...


def development_only(manifest):
    """Accept missing test exports only for explicit development-only campaigns."""
    if manifest.get('schema') == 'study_development_v1':
        splits = manifest['splits']
        if (set(splits)!={'train','valid'} or not all(splits.values())
                or manifest['final_holdout_available'] is not False
                or any(set(files)!={'train','valid'} for files in manifest['files'].values())
                or splits['train']!=list(manifest['energy_gauge']['fitted_ids'])):
            raise ValueError('Invalid study manifest')
        ids = splits['train']+splits['valid']
        groups = manifest['groups']
        if (len(ids)!=len(set(ids)) or set(ids)!=set(groups) or not all(groups.values())
                or {groups[k] for k in splits['train']} & {groups[k] for k in splits['valid']}):
            raise ValueError('Study role overlap')
        return True
    if manifest.get('schema') != 'qe_water_development_v1':
        return False
    import json
    reservation = manifest['reservation']
    if sha256(reservation['path']) != reservation['sha256']:
        raise ValueError('Changed development plan')
    plan = json.loads(Path(reservation['path']).read_text())
    if (manifest['final_holdout_available'] is not False or plan['development_only'] is not True
            or plan['method'] != manifest['provenance']['method']
            or set(manifest['splits']) != {'train', 'valid'}
            or any(set(files) != {'train','valid'} for files in manifest['files'].values())
            or manifest['splits']['train'] != list(manifest['energy_gauge']['fitted_ids'])):
        raise ValueError('Invalid development manifest')
    reserved = {k for k,v in plan['groups'].items() if v['role'] == 'reserved'}
    if not reserved:
        raise ValueError('Missing independent reservations')
    for role in ('train','valid'):
        groups = set(manifest['groups'][role])
        ids = manifest['splits'][role]
        if (not ids or len(ids) != len(set(ids)) or {k.rsplit('-',1)[0] for k in ids} != groups
                or any(plan['groups'][k]['role'] != role for k in groups)):
            raise ValueError('Invalid development roles')
    return True


def training_paths(manifest, backend):
    files = manifest['files'][backend]
    paths = [Path(files[k]['path']) for k in ('train','valid')]
    assert_training_inputs(manifest,backend,paths)
    return BackendDataPaths(*paths,None if development_only(manifest) else Path(files['test']['path']))


def assert_training_inputs(manifest, backend, paths):
    files=manifest['files'][backend]
    allowed={Path(files[k]['path']).resolve():files[k]['sha256'] for k in ['train','valid']}
    # Cross-backend paths may have different key encodings but remain frozen inputs.
    if development_only(manifest):
        enforce_firewall([files['train']['path']],files['valid']['path'])
    else:
        for other in manifest['files'].values():
            enforce_firewall(paths,other['test']['path'])
    for path in paths:
        p=Path(path).resolve()
        if p not in allowed or sha256(p)!=allowed[p]:
            raise ValueError(f'Unapproved or modified training/validation file: {p}')


def prepare_water_md(backend,artifact,system,protocol):
    import numpy as np
    if not system.pbc.all() or abs(np.linalg.det(system.cell.array))<1e-8:
        raise UnsupportedFeature('Only fully periodic nondegenerate water boxes supported')
    if set(system.numbers)!={1,8} or sum(system.numbers==1)!=2*sum(system.numbers==8):
        raise UnsupportedFeature('Only H/O water supported')
    if protocol.get('total_charge_e')!=0:
        raise UnsupportedFeature('Explicit neutral total_charge_e=0 required')
    if protocol.get('ensemble')!='NVE' or protocol.get('thermostat') is not None:
        raise UnsupportedFeature('This adapter supports thermostat-free NVE only')
    if not artifact.model_path.is_file(): raise FileNotFoundError(artifact.model_path)
    return MDJob(backend,Path(protocol['run_dir']),protocol,artifact,system.copy())
