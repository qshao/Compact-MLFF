"""Frozen P6 contracts, including an explicit fail-closed scientific mode."""
import json
import math
from pathlib import Path
import yaml
from compact_mlff.data.split import sha256
from compact_mlff.project import project_root


def scientific_criteria_ready(criteria):
    if criteria.get('status')!='APPROVED' or not isinstance(criteria.get('human_approval'),(str,dict)) or not criteria['human_approval']:
        return False
    limits=criteria.get('energy_force_thresholds')
    if not isinstance(limits,dict):return False
    for name in ['energy_RMSE_eV_atom','force_RMSE_eV_A']:
        value=limits.get(name)
        if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<0:return False
    drift=criteria.get('NVE_scientific_drift_threshold')
    return (isinstance(drift,(int,float)) and not isinstance(drift,bool) and math.isfinite(drift) and drift>=0
            and isinstance(criteria.get('RDF_acceptance_thresholds'),dict) and bool(criteria['RDF_acceptance_thresholds'])
            and isinstance(criteria.get('independent_property_reference'),dict) and bool(criteria['independent_property_reference']))


def load_protocol(path,freeze_path=None,*,verify_inputs=True,require_scientific=False):
    path=Path(path).resolve();root=project_root()
    freeze_path=Path(freeze_path) if freeze_path else root/'reports/p6/PROTOCOL_FREEZE.json'
    frozen=json.loads(freeze_path.read_text())
    if sha256(path)!=frozen['protocol_sha256']:
        raise ValueError('Frozen P6 protocol changed; create an explicit new version')
    p=yaml.safe_load(path.read_text())
    if p['mode'] not in ['engineering_exploratory','scientific_confirmation']:
        raise ValueError('Unknown P6 qualification mode')
    if p['domain']['elements']!=['H','O'] or p['domain']['pbc']!=[True]*3 or p['domain']['charge_e']!=0:
        raise ValueError('Only neutral fully periodic H/O water is authorized')
    if p['hardware']['max_concurrent_gpu_jobs']!=1:
        raise ValueError('Exactly one GPU-heavy job at a time is required')
    md=p['md'];nvt=md['nvt']
    for name in ['equilibration_steps','production_steps','sampling_stride_steps','production_block_steps','checkpoint_stride_steps']:
        if type(nvt[name]) is not int or nvt[name]<1:raise ValueError(f'Positive explicit workload required: {name}')
    if nvt['production_steps']%nvt['production_block_steps'] or nvt['equilibration_steps']%nvt['sampling_stride_steps'] or nvt['production_steps']%nvt['sampling_stride_steps']:
        raise ValueError('Sampling/equilibration/block boundaries must be exact')
    if p['benchmark']['measured_repeats']<3 or not p['benchmark']['warmup_required']:
        raise ValueError('Warm-up and at least three timing repetitions required')
    if md['nve_thermostat'] is not None or md['timestep_fs']<=0:
        raise ValueError('NVE drift must be thermostat-free at a positive timestep')
    criteria=p['scientific_criteria']
    science=scientific_criteria_ready(criteria)
    if (require_scientific or p['mode']=='scientific_confirmation') and not science:
        raise ValueError('Scientific thresholds/reference/explicit approval are missing')
    if verify_inputs:
        prerequisite=json.loads((root/p['P5_evidence']).read_text())
        if prerequisite['status']!='P5_REAL_RESIDUAL_PASS':
            raise ValueError('Actual reviewed P5 residual prerequisite is missing')
        for name in ['parent','residual']:
            if sha256(p['reference'][name+'_manifest'])!=p['reference'][name+'_manifest_sha256']:
                raise ValueError(f'Frozen {name} data manifest changed')
        source=root/p['numerical']['implementation']
        if sha256(source)!=p['numerical']['implementation_sha256']:
            raise ValueError('Frozen numerical implementation changed')
        if sha256(p['candidates']['C5_config'])!=p['candidates']['C5_config_sha256']:
            raise ValueError('Frozen C5 training configuration changed')
        inventory=Path(frozen.get('candidate_inventory_frozen_copy',p['candidates']['inventory']))
        if sha256(inventory)!=frozen['candidate_inventory_sha256']:
            raise ValueError('Frozen candidate design changed')
        parent=json.loads(Path(p['reference']['parent_manifest']).read_text())
        roles=[set(parent['splits'][name]) for name in ['train','valid','test']]
        if any(roles[i]&roles[j] for i in range(3) for j in range(i)):
            raise ValueError('Frozen split IDs overlap')
        if set(parent['energy_gauge']['fitted_ids'])!=roles[0]:
            raise ValueError('Energy gauge used non-training IDs')
    return p
