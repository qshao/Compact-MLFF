"""Candidate-specific research passports derived from real P6 evidence."""
import json
from pathlib import Path
from compact_mlff.data.split import sha256
from compact_mlff.optimization.candidates import candidate_matrix
from compact_mlff.optimization.eligibility import qualify
from compact_mlff.project import project_root
from compact_mlff.resources import utc
from .runner import load_artifact


def checked_evidence(evidence):
    if not evidence:return None
    path=Path(evidence['path'])
    if sha256(path)!=evidence['sha256']:raise ValueError('Passport source evidence changed since report generation')
    return {'evidence':evidence,'measurements':json.loads(path.read_text())}


def passport_record(candidate,selection,accuracy,p,parent):
    if not candidate['runnable']:raise ValueError('No passport model without a real checkpoint')
    if selection['model_sha256']!=candidate['model_sha256'] or accuracy['model_sha256']!=candidate['model_sha256']:
        raise ValueError('Passport evidence checkpoint differs from registered model')
    eligibility=qualify(selection,p['scientific_criteria'])
    if eligibility['eligibility']!=selection['eligibility'] or eligibility['scientific_eligibility']!=selection['scientific_eligibility']:
        raise ValueError('Passport eligibility does not reproduce from actual evidence')
    artifact=load_artifact(candidate['artifact']);meta=artifact.metadata
    if sha256(artifact.model_path)!=candidate['model_sha256']:raise ValueError('Passport model changed')
    classification=candidate['classification'];cid=candidate['candidate_id']
    if classification=='EXPLICIT_RESIDUAL':
        physics={'equation':'E_total = E_D3_baseline + E_MACE_residual + restored train-only constant; F_total = F_D3 + F_MACE_residual',
            'definition':meta['residual'],'extra_terms':False,
            'reference_relation':'Both E and F residual labels subtract this exact baseline. D3 is not a claim of explicit Coulomb physics; the residual fits the remaining total DFT reference. Chosen cutoff/CN smoothing is not bit-identical historical CP2K dispersion.'}
    elif cid=='C2':
        physics={'equation':'E_total = pinned upstream coupled MACELES energy; F_total = -gradient(E_total), including latent-channel response',
            'definition':meta['long_range'],'extra_terms':False,
            'charge_scope':'Chemically neutral reference; LES latent channels are not physical atomic charges. remove_mean controls BEC, not energy charge projection.'}
    elif cid=='C3':
        physics={'equation':'E_total = pinned upstream native qNEP coupled local/learned-charge Ewald energy; F_total = its complete upstream energy gradient',
            'definition':meta['physical_terms'],'model_header':meta['model_header'],'runtime_command':'kspace ewald',
            'extra_terms':False,'charge_scope':'Verified neutral fully periodic mode; no physical atomic-charge or polarization validation claim'}
    else:
        physics={'equation':'E_total = local ML total-reference energy plus restored train-only constant; F_total = -gradient(E_total)',
            'definition':'Total DFT-reference fitting; no separate external electrostatics/dispersion term','extra_terms':False}
    return {'candidate_id':cid,'generated_utc':utc(),'document_type':'LOCAL_RESEARCH_POTENTIAL_PASSPORT',
        'model_type':candidate.get('model_family',artifact.backend),'classification':classification,
        'model_path':str(artifact.model_path),'model_sha256':candidate['model_sha256'],'model_bytes':candidate['model_bytes'],
        'artifact':candidate['artifact'],'artifact_sha256':candidate['artifact_sha256'],
        'eligibility':selection['eligibility'],'scientific_eligibility':selection['scientific_eligibility'],
        'application_validated':selection['scientific_eligibility']=='PASS',
        'physics':physics,'elements':['H','O'],'supported_PBC':[True,True,True],'reference_total_charge_e':0,
        'reference_method':p['reference']['reference_method'],
        'energy_gauge':meta['energy_gauge'],
        'reference_manifest_sha256':p['reference']['parent_manifest_sha256'],
        'validation_ids':parent['splits']['valid'],'training_count':p['reference']['train_count'],
        'holdout_status':p['reference']['holdout_status'],
        'study_state':{name:p['domain'][name] for name in ['temperature_K','imposed_density_kg_m3','water_number_density_A_minus3','initial_cell_A','starting_configuration_id']},
        'initial_geometry_preparation':p['domain'].get('initial_geometry_preparation'),
        'prior_engineering_attempts':p.get('prior_engineering_attempts',[]),
        'valid_state_range':'Intended scope is the documented fixed-volume nonreactive H/O-water study. Actual tests are only those listed in this evidence. No independently validated temperature, density, pressure, composition or reactive range is established.',
        'chemical_envelope':p['md']['chemical_envelope'],
        'total_reference_metrics':accuracy.get('metrics'),'energy_force_uncertainty':accuracy.get('uncertainty'),
        'accuracy_evidence':accuracy.get('evidence'),'numerical_status':selection['numerical_status'],
        'numerical_checks':checked_evidence(selection.get('numerical_evidence')),
        'MD_evidence':{phase:checked_evidence(proof) for phase,proof in selection.get('MD_evidence',{}).items()},
        'property_evidence':checked_evidence(selection.get('property_evidence')),
        'MD_status':selection['md_status'],'property_status':selection['property_status'],
        'property_deviation':selection.get('property_deviation'),
        'property_reference':'NOT_AVAILABLE: no verified matching independent300K property reference',
        'property_convergence':selection.get('property_convergence','PENDING_ACTUAL_SAMPLING'),
        'NVE_drift_abs_eV_atom_ps':selection.get('NVE_drift_abs_eV_atom_ps'),
        'NVE_drift_estimate':checked_evidence(selection.get('NVE_drift_evidence')),
        'full_MD_benchmark':{key:selection.get(key) for key in ['benchmark_measured','benchmark_repeats','MD_seconds_per_step','steps_per_s_median','ns_per_day_median','steps_per_s_sample_std']},
        'benchmark_conditions':p['benchmark'],'MD_conditions':p['md'],'training_config':meta['config'],
        'full_benchmark_evidence':checked_evidence(selection.get('benchmark_evidence')),
        'missing_features':['No scientific qualification while criteria/reference are unspecified',
            'No validated stress/virial/NPT/pressure/equilibrium density',
            'No diffusion, dielectric, free-energy or transferability validation',
            'Single screening training seed; no seed-robust superiority claim']+
            (['Native GPUMD Langevin RNG has no exposed deterministic seed or exact restart'] if artifact.backend!='mace' else []),
        'legal_redistribution':'Local research only. Reference-data and trained-model redistribution rights are not established. '+
            ('Pinned LES license is UNKNOWN. ' if cid=='C2' else '')+
            'Upstream code notices are in UPSTREAM_LOCK.md. No raw reference labels/coordinates or dependencies are redistributed from this passport.',
        'reproduction':'reports/p6/P6_REPRODUCE.md; scripts/p6_dynamics.py, p6_benchmark.py and p6_report.py use exact artifact hashes and frozen protocol. An explicit residual checkpoint must be composed with its original baseline.',
        'interpretation':'Cross-engine throughput describes the complete model/engine/physics configuration, not intrinsic neural acceleration. Short NVE or RDF measurement does not establish application validation.'}


def generate_passports(p,selection_path,accuracy_path,directory):
    root=project_root();out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((root/'reports/p6/PROTOCOL_FREEZE.json').read_text())
    selection=json.loads(Path(selection_path).read_text());accuracy=json.loads(Path(accuracy_path).read_text())
    if selection['protocol_sha256']!=frozen['protocol_sha256'] or accuracy['protocol']!=p:
        raise ValueError('Passport protocol differs from selected evidence')
    parent=json.loads(Path(p['reference']['parent_manifest']).read_text())
    if sha256(p['reference']['parent_manifest'])!=p['reference']['parent_manifest_sha256']:raise ValueError('Reference manifest changed')
    candidates=candidate_matrix(p,frozen['candidate_inventory_frozen_copy'],root/'runs/p6/residual_tiny_training_001/artifact.json')
    selections={r['candidate_id']:r for r in selection['all_candidates']};accuracies={r['candidate_id']:r for r in accuracy['candidates']}
    index={'generated_utc':utc(),'protocol_sha256':frozen['protocol_sha256'],
        'selection_evidence':str(Path(selection_path).resolve()),'selection_sha256':sha256(selection_path),
        'accuracy_evidence':str(Path(accuracy_path).resolve()),'accuracy_sha256':sha256(accuracy_path),
        'source_sha256':sha256(__file__),'passports':[],'pending':[]}
    for candidate in candidates:
        cid=candidate['candidate_id']
        if not candidate['runnable']:
            index['pending'].append({'candidate_id':cid,'reason':'No actual research checkpoint yet; no model passport fabricated'})
            continue
        record=passport_record(candidate,selections[cid],accuracies[cid],p,parent)
        target=out/f'{cid}.json';target.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        md=['# '+cid+' research potential passport','',
            f'Classification: {record["classification"]}. Eligibility: {record["eligibility"]}.',
            f'Scientific eligibility: {record["scientific_eligibility"]}. Application validated: {record["application_validated"]}.',
            '',record['physics']['equation'],'',f'Model SHA256: {record["model_sha256"]}.',
            '',record['valid_state_range'],'',record['interpretation'],'',record['legal_redistribution'],
            '',f'See {cid}.json for exact reference/validation IDs, total E/F metrics and uncertainty, MD/property status, timing conditions, supported modes and reproduction.']
        (out/f'{cid}.md').write_text('\n'.join(md)+'\n')
        index['passports'].append({'candidate_id':cid,'file':target.name,'sha256':sha256(target)})
    (out/'INDEX.json').write_text(json.dumps(index,indent=2)+'\n')
    return index
