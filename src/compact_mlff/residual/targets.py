"""Both-label residual subtraction with reversible train-only gauge and firewall."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from compact_mlff.data.energy_gauge import EnergyGauge
from compact_mlff.data.extxyz import write_records,read_records
from compact_mlff.data.schema import Record
from compact_mlff.data.schema import validate_provenance
from compact_mlff.data.split import sha256
from compact_mlff.physics.cache import PhysicsCache
from compact_mlff.physics.registry import create_physics
from compact_mlff.resources import utc
from compact_mlff.workflow.runner import records_for_role


def subtract_physics(record,physical):
    physical.validate(record.atoms)
    return Record(record.id,record.atoms.copy(),record.energy_eV-physical.energy_eV,
                  np.asarray(record.forces_eV_per_A)-physical.forces_eV_per_A,record.group_id)


def prepare_residual_data(parent_manifest,physics_config,physics_probe,directory,cache_directory,
                          train_limit=None,valid_limit=None):
    parent_path=Path(parent_manifest);parent=json.loads(parent_path.read_text())
    validate_provenance(parent['provenance'])
    evaluator=create_physics(physics_config)
    probe_path=Path(physics_probe);probe=json.loads(probe_path.read_text())
    if probe['status']!='PASS' or probe['physics_fingerprint']!=evaluator.fingerprint():
        raise ValueError('A passing real physics probe with the identical fingerprint is required')
    if probe['manifest_sha256']!=sha256(parent_path):
        raise ValueError('Physics probe and parent dataset differ')
    roles={key:set(parent['splits'][key]) for key in ['train','valid','test']}
    if any(a&b for i,a in enumerate(roles.values()) for b in list(roles.values())[i+1:]):
        raise ValueError('Parent split IDs overlap')
    if set(parent['energy_gauge']['fitted_ids'])!=roles['train']:
        raise ValueError('Parent gauge used non-training frames')
    out=Path(directory).resolve();out.mkdir(parents=True,exist_ok=False)
    cache=PhysicsCache(cache_directory,evaluator)
    residuals={};physical_arrays={};maximum_e=maximum_f=0.
    for role,limit in [('train',train_limit),('valid',valid_limit)]:
        source=parent['files']['mace'][role]
        if source['role']!=role or sha256(source['path'])!=source['sha256']:
            raise ValueError('Parent input bytes/roles changed')
        records=records_for_role(parent,'mace',role)
        if [r.id for r in records]!=parent['splits'][role]:
            raise ValueError('Parent record IDs differ from frozen split')
        if limit is not None:
            if type(limit) is not int or limit<1:raise ValueError('Explicit positive smoke subset size required')
            records=records[:limit]
        residuals[role]=[];energies=[];forces=[];ids=[]
        for index,record in enumerate(records):
            if record.id in roles['test']:raise ValueError('Final holdout cannot enter residual generation')
            physical=cache.get(record.atoms);residual=subtract_physics(record,physical)
            maximum_e=max(maximum_e,abs(physical.energy_eV+residual.energy_eV-record.energy_eV))
            maximum_f=max(maximum_f,float(np.max(abs(physical.forces_eV_per_A+residual.forces_eV_per_A-record.forces_eV_per_A))))
            residuals[role].append(residual);energies.append(physical.energy_eV);forces.append(physical.forces_eV_per_A);ids.append(record.id)
            if index%25==0 or index==len(records)-1:
                with (out/'progress.jsonl').open('a') as handle:
                    handle.write(json.dumps({'utc':utc(),'role':role,'frames':index+1,'total':len(records),
                        'cache_hits':cache.hits,'cache_misses':cache.misses})+'\n')
                print(role,index+1,'/',len(records),flush=True)
        physical_arrays[role]={'ids':np.asarray(ids),'energy_eV':np.asarray(energies),'forces_eV_per_A':np.stack(forces)}
    evaluator.close()
    tolerance={'energy_eV':1e-8,'force_eV_per_A':1e-8}
    if maximum_e>tolerance['energy_eV'] or maximum_f>tolerance['force_eV_per_A']:
        raise ValueError('Both-label residual reconstruction failed')
    gauge=EnergyGauge.fit(residuals['train'],allowed_ids=roles['train'])
    files={};roundtrip={}
    for role in ['train','valid']:
        path=out/f'p5_residual_{role}.extxyz'
        write_records(path,residuals[role],gauge,'mace')
        restored=read_records(path,gauge,'mace')
        de=max(abs(x.energy_eV-y.energy_eV) for x,y in zip(restored,residuals[role]))
        df=max(float(np.max(abs(x.forces_eV_per_A-y.forces_eV_per_A))) for x,y in zip(restored,residuals[role]))
        if de>tolerance['energy_eV'] or df>tolerance['force_eV_per_A']:
            raise ValueError('Serialized residual labels did not roundtrip')
        files[role]={'path':str(path),'sha256':sha256(path),'role':role,'count':len(restored)}
        np.savez_compressed(out/f'physical_{role}.npz',**physical_arrays[role])
        roundtrip[role]={'energy_max_abs_eV':de,'force_max_abs_eV_per_A':df}
    # The original final path/hash is firewall metadata only. It is never parsed,
    # evaluated, transformed or passed as a training/validation input here.
    files['test']=parent['files']['mace']['test']
    result={'status':'PASS','created_utc':utc(),'seed':parent['seed'],
            'provenance':{**parent['provenance'],'label_semantics':'EXPLICIT_RESIDUAL: reference minus selected physical E AND F'},
            'splits':{'train':[r.id for r in residuals['train']], 'valid':[r.id for r in residuals['valid']],
                      'test':parent['splits']['test']},
            'energy_gauge':asdict(gauge),'files':{'mace':files},
            'parent_manifest':str(parent_path.resolve()),'parent_manifest_sha256':sha256(parent_path),
            'parent_energy_gauge':parent['energy_gauge'],
            'residual':{'classification':'EXPLICIT_RESIDUAL','physics_config':str(Path(physics_config).resolve()),
                        'physics_config_sha256':sha256(physics_config),'physics_fingerprint':evaluator.fingerprint(),
                        'physics_provenance':evaluator.provenance(),'physics_probe':str(probe_path.resolve()),
                        'physics_probe_sha256':sha256(probe_path),'stress_supported':False},
            'reconstruction_max_errors':{'energy_eV':maximum_e,'force_eV_per_A':maximum_f},
            'roundtrip_max_errors':roundtrip,'roundtrip_tolerance':tolerance,
            'cache':{'hits':cache.hits,'misses':cache.misses,'directory':str(Path(cache_directory).resolve())},
            'scientific_scope':'Explicit residual fit; total-potential metrics must add back identical physics. Historical holdout not new independent evidence.'}
    path=out/'p5_residual_manifest.json';path.write_text(json.dumps(result,indent=2)+'\n')
    for path in out.glob('*.extxyz'):path.chmod(0o444)
    path=out/'p5_residual_manifest.json';path.chmod(0o444)
    return result
