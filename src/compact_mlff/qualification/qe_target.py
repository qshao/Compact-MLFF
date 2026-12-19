"""Require a shared QE method, state and independently audited roles at sealing."""
import json
from pathlib import Path

from compact_mlff.data.split import sha256
from compact_mlff.physics.base import content_hash

TARGET = 'QE_7.6_PBE_PAW_PES'


def verify_target(protocol, artifact, ef, structural):
    refs = protocol['references']
    if refs['target_basis'] != TARGET:
        inputs = artifact.metadata.get('training_inputs')
        if inputs is not None and 'test' not in inputs:
            raise ValueError('Development-only QE training requires a QE approval')
        return
    if refs.get('qe_validator_sha256') != sha256(__file__):
        raise ValueError('QE verifier needs an approved digest')
    dataset = Path(artifact.metadata['config']['manifest'])
    if sha256(dataset) != refs['training_dataset_sha256']:
        raise ValueError('Selected model dataset changed')
    manifest = json.loads(dataset.read_text())
    method = refs['method_sha256']
    if (manifest.get('schema')!='qe_water_development_v1' or manifest['provenance']['method']!=method
            or manifest['energy_gauge']!=artifact.metadata['energy_gauge']
            or artifact.metadata['training_inputs']!=manifest['files'][artifact.backend if artifact.backend!='qnep' else 'nep']):
        raise ValueError('Model training provenance or energy convention differs')
    reservation = manifest['reservation']
    if sha256(reservation['path'])!=reservation['sha256']:
        raise ValueError('Changed sampling plan')
    plan = json.loads(Path(reservation['path']).read_text())
    identity = plan['settings']
    state = protocol['application']
    if (content_hash(identity)!=method or plan['method']!=method or identity['engine']!='qe'
            or plan['target']!='PBE PAW no added dispersion'
            or state['temperature_K']!=plan['temperature_K']
            or state['imposed_density_kg_m3']!=plan['density_kg_m3']
            or state['charge_e']!=0 or state['property_atoms']!=[192] or state['pbc']!=[True]*3):
        raise ValueError('Method fingerprint or application state mismatch')
    excluded = set(manifest['splits']['train']+manifest['splits']['valid'])
    reserved = {k for k,v in plan['groups'].items() if v['role']=='reserved'}
    claimed = set()
    for record,kind in ((ef,'independent_confirmation'),(structural,'direct_qe_aimd')):
        parents = record['parent_groups']
        ids = record['configuration_ids']
        if (record['status']!='AUDITED_APPROVED' or record['role']!=kind
                or record['method_sha256']!=method or record['application']!=state
                or not parents or len(parents)!=len(set(parents)) or not set(parents)<=reserved
                or claimed.intersection(parents) or not ids or len(set(ids))!=len(ids)
                or excluded.intersection(ids)):
            raise ValueError('Incompatible state, methods or overlapping reference roles')
        claimed.update(parents)
        excluded.update(ids)
    if (len(ef['configuration_group_ids']) != len(ef['configuration_ids'])
            or set(ef['configuration_group_ids']) != set(ef['parent_groups'])):
        raise ValueError('E/F groups do not match the independent reservation')
    chain = structural['ordered_trajectory_audit']
    if chain['status']!='PASS' or sha256(chain['path'])!=chain['sha256']:
        raise ValueError('Missing independent ordered QE AIMD audit')
    proof = json.loads(Path(chain['path']).read_text())
    if (proof['method_sha256']!=method or proof['status']!='PASS'
            or proof['role']!='direct_qe_aimd' or proof['parent_groups']!=structural['parent_groups']
            or proof['configuration_ids']!=structural['configuration_ids']
            or proof['data_sha256']!=structural['data_sha256']
            or any(proof[k] is not True for k in ('steps_contiguous','scf_converged','restart_verified',
                                                  'thermostat_verified','cell_verified','stationarity_verified'))):
        raise ValueError('Incomplete AIMD evidence')
