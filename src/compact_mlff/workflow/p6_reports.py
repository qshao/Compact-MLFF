"""Evidence-bound P6 matrix exports; missing measurements remain missing."""
import json
from pathlib import Path
import numpy as np
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.water_dynamics import numerical_gate,json_hash
from compact_mlff.optimization.candidates import candidate_matrix
from compact_mlff.optimization.eligibility import qualify
from compact_mlff.optimization.pareto import selection_report
from compact_mlff.project import project_root
from compact_mlff.resources import utc
from .p6_accuracy import accuracy_report,write_csv


def checked_dynamics(directory,candidate,p,phase):
    path=Path(directory)/'run_status.json'
    if not path.is_file():return None
    report=json.loads(path.read_text());binding=report['binding']
    if (binding['model_sha256']!=candidate['model_sha256'] or binding['physics_fingerprint']!=candidate.get('physics_fingerprint')
        or binding['frozen_protocol_content_sha256']!=json_hash(p) or binding['phase']!=phase):
        raise ValueError('Dynamics model/physics/protocol/phase does not match this comparison')
    if report['status'] in ['NVT_STABLE','MD_SMOKE_STABLE']:
        if report['scope']=='SMOKE_TEST_ONLY':raise ValueError('Smoke workload cannot stand in for full P6 sampling')
        target=p['md']['nve_steps'] if phase=='NVE' else p['md']['nvt']['equilibration_steps']+p['md']['nvt']['production_steps']
        if report['completed_step']!=target or report['GPU_force_inference'] is not True:raise ValueError('Actual completed CUDA dynamics required')
    return {'report':report,'path':str(path),'sha256':sha256(path)}


def checked_benchmark(directory,candidate,p):
    path=Path(directory)/'benchmark.json'
    if not path.is_file():return None
    report=json.loads(path.read_text())
    if report['model_sha256']!=candidate['model_sha256'] or report['protocol']!=p or report.get('physics_fingerprint')!=candidate.get('physics_fingerprint'):
        raise ValueError('Benchmark model/physics/protocol changed')
    if report['status']=='PASS':
        if report['GPU_force_inference'] is not True or sorted(r['atoms'] for r in report['measurements'])!=sorted(p['benchmark']['atom_counts']):
            raise ValueError('Required real GPU box measurements missing')
        for row in report['measurements']:
            if row['benchmark_repeats']<3 or not row['benchmark_measured'] or len(row['MD_repetitions'])!=row['benchmark_repeats']:
                raise ValueError('Required actual timing repetitions missing')
    return {'report':report,'path':str(path),'sha256':sha256(path)}


def matrix_report(p,matrix,directory,command):
    root=project_root();matrix=Path(matrix);out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    accuracy=accuracy_report(p,out/'accuracy',command)
    metrics={r['candidate_id']:r for r in accuracy['candidates']}
    frozen=json.loads((root/'reports/p6/PROTOCOL_FREEZE.json').read_text())
    candidates=candidate_matrix(p,frozen['candidate_inventory_frozen_copy'],root/'runs/p6/residual_tiny_training_001/artifact.json')
    records=[];numerical=[];stability=[];performance=[];rdf_rows=[];sources=[]
    for candidate in candidates:
        cid=candidate['candidate_id'];base={'candidate_id':cid,'classification':candidate['classification'],
            'model_sha256':candidate.get('model_sha256'),'physics_fingerprint':candidate.get('physics_fingerprint'),
            'model_bytes':candidate.get('model_bytes'),'generating_command':command,'protocol_sha256':frozen['protocol_sha256']}
        row={**base,'runnable':candidate['runnable'],'numerical_status':'PENDING','md_status':'PENDING',
            'property_status':'NOT_AVAILABLE','property_deviation':None,'property_reference_verified':False,
            'uncertainty_adequate':False,'benchmark_measured':False,'benchmark_repeats':0}
        result=metrics[cid]
        if result['status']=='TOTAL_REFERENCE_RECHECKED':
            row.update(total_energy_RMSE_eV_atom=result['metrics']['energy_eV_per_atom']['RMSE'],
                       total_force_RMSE_eV_A=result['metrics']['force_components_eV_per_A']['RMSE'],
                       energy_force_uncertainty=result['uncertainty'])
        if candidate['runnable']:
            try:proof=numerical_gate(candidate,require_pass=False)
            except FileNotFoundError:proof=None
            if proof:
                detail=json.loads(Path(proof['path']).read_text());row['numerical_status']=detail['status']
                probe_id=detail.get('structure_id')
                if probe_id is None and candidate['classification']=='EXPLICIT_RESIDUAL':
                    identity_path=Path(proof['path']).parent/'md_protocol.json'
                    probe_id=json.loads(identity_path.read_text())['starting_configuration_id']
                    proof['probe_identity_source']={'path':str(identity_path),'sha256':sha256(identity_path),
                        'export_scope':'Configuration ID only; original initial coordinates/momenta are not exported'}
                proof['probe_configuration_id']=probe_id
                proof['probe_geometry_role']='Original validation coordinates, not prepared MD starting coordinates'
                row['numerical_evidence']=proof
                numerical.append({**base,'status':detail['status'],'precision':detail['precision'],
                    'probe_configuration_id':probe_id,'probe_geometry_role':proof['probe_geometry_role'],
                    'finite_difference_max_errors_eV_A_json':json.dumps([r['max_abs_eV_per_A'] for r in detail['finite_difference']]),
                    'finite_difference_steps_A_json':json.dumps([r['displacement_A'] for r in detail['finite_difference']]),
                    'finite_difference_tolerance_eV_A':detail['finite_difference_tolerance_eV_per_A'],
                    'symmetries_json':json.dumps(detail['symmetries'],sort_keys=True),
                    'symmetry_tolerances_json':json.dumps(detail['symmetry_tolerances'],sort_keys=True),
                    'stress':detail['stress'],'evidence':proof['path'],'evidence_sha256':proof['sha256']})
                sources.append(proof)
            else:numerical.append({**base,'status':'PENDING_ACTUAL_PROOF'})
        else:numerical.append({**base,'status':'CHECKPOINT_PENDING'})
        nve=checked_dynamics(matrix/f'{cid}_nve',candidate,p,'NVE') if candidate['runnable'] else None
        nvt=checked_dynamics(matrix/f'{cid}_nvt',candidate,p,'NVT') if candidate['runnable'] else None
        for phase,evidence in [('NVE',nve),('NVT',nvt)]:
            if not evidence:
                skipped=(phase=='NVT' and nve and nve['report']['status']=='FAILED_HEALTH')
                stability.append({**base,'phase':phase,'status':'NOT_RUN_REJECT_UNSTABLE' if skipped else 'PENDING_ACTUAL_DYNAMICS'});continue
            detail=evidence['report'];state={**base,'phase':phase,'status':detail['status'],
                'completed_step':detail.get('completed_step'),'GPU_force_inference':detail.get('GPU_force_inference'),
                'reason':detail.get('reason'),'evidence':evidence['path'],'evidence_sha256':evidence['sha256']}
            row.setdefault('MD_evidence',{})[phase]={k:v for k,v in evidence.items() if k!='report'}
            if detail['status']=='FAILED_HEALTH':row['md_status']='DOMAIN_FAILURE'
            elif row['md_status']!='DOMAIN_FAILURE' and detail['status'] in ['NVT_STABLE','MD_SMOKE_STABLE']:
                if phase=='NVE':row['md_status']='MD_SMOKE_STABLE'
                elif nve and nve['report']['status']=='MD_SMOKE_STABLE':row['md_status']='NVT_STABLE'
            drift_path=Path(evidence['path']).parent/'nve_stability.json'
            if phase=='NVE' and drift_path.is_file():
                drift=json.loads(drift_path.read_text())
                if drift['model_sha256']!=candidate['model_sha256']:raise ValueError('Drift checkpoint differs')
                state.update(drift_eV_atom_ps=drift['drift_eV_per_atom_per_ps'],
                             drift_uncertainty_json=json.dumps(drift['uncertainty_estimates']),
                             integration_duration_ps=drift['integration_duration_ps'],measured_span_ps=drift['measured_span_ps'])
                row['NVE_drift_abs_eV_atom_ps']=abs(drift['drift_eV_per_atom_per_ps'])
                row['NVE_drift_evidence']={'path':str(drift_path),'sha256':sha256(drift_path)}
                sources.append({'path':str(drift_path),'sha256':sha256(drift_path)})
            stability.append(state);sources.append({k:v for k,v in evidence.items() if k!='report'})
        bench=checked_benchmark(matrix/f'{cid}_benchmark',candidate,p) if candidate['runnable'] else None
        if bench:
            row['benchmark_evidence']={k:v for k,v in bench.items() if k!='report'}
            if not bench['report']['measurements']:
                performance.append({**base,'status':bench['report']['status'],'evidence':bench['path'],'evidence_sha256':bench['sha256']})
            for measurement in bench['report']['measurements']:
                performance.append({**base,**{k:v for k,v in measurement.items() if not isinstance(v,(list,dict))},
                    'status':bench['report']['status'],'MD_repetitions_json':json.dumps(measurement['MD_repetitions']),
                    'force_only_json':json.dumps(measurement['force_only']),'components_json':json.dumps(measurement['components']),
                    'evidence':bench['path'],'evidence_sha256':bench['sha256']})
                if bench['report']['status']=='PASS' and measurement['atoms']==192:
                    for key in ['MD_seconds_per_step','benchmark_repeats','benchmark_measured','steps_per_s_median','ns_per_day_median','steps_per_s_min','steps_per_s_max','steps_per_s_sample_std']:
                        row[key]=measurement[key]
            sources.append({k:v for k,v in bench.items() if k!='report'})
        else:performance.append({**base,'status':'NOT_RUN_REJECT_UNSTABLE' if row['md_status']=='DOMAIN_FAILURE' else 'PENDING_ACTUAL_BENCHMARK'})
        rdf_path=matrix/f'{cid}_nvt/water_rdf.json'
        if rdf_path.is_file():
            rdf=json.loads(rdf_path.read_text())
            rdf_hash=sha256(rdf_path)
            if not nvt or nvt['report']['status']!='NVT_STABLE' or rdf['scope']!='PRODUCTION' or rdf['model_sha256']!=candidate['model_sha256']:
                raise ValueError('Full completed matched NVT required for property export')
            row['property_status']=rdf['status'];row['property_deviation']=None
            row['property_evidence']={'path':str(rdf_path),'sha256':rdf_hash}
            row['property_convergence']=rdf['convergence']
            for pair,values in rdf['pairs'].items():
                for i,radius in enumerate(rdf['r_A']):
                    rdf_rows.append({**base,'pair':pair,'radius_A':radius,'g_dimensionless':values['g'][i],
                        'block_standard_error':values['block_standard_error'][i],'CI95_halfwidth':values['confidence95_halfwidth'][i],
                        'effective_samples':values['effective_samples'][i],
                        'absolute_half_mean_difference':values['absolute_half_mean_difference'][i],
                        'status':rdf['status'],'production_frames':rdf['production_frames'],'production_duration_ps':rdf['production_duration_ps'],
                        'blocks':rdf['primary_blocks'],'block_duration_ps':rdf['block_duration_ps'],
                        'reference_deviation':'NOT_AVAILABLE: matching independent reference absent',
                        'evidence':str(rdf_path),'evidence_sha256':rdf_hash})
            sources.append({'path':str(rdf_path),'sha256':rdf_hash})
        else:rdf_rows.append({**base,'status':'NOT_RUN_REJECT_UNSTABLE' if row['md_status']=='DOMAIN_FAILURE' else 'PENDING_ACTUAL_SAMPLING'})
        records.append(qualify(row,p['scientific_criteria']))
    decision=selection_report(records)
    matrix_status_path=matrix/'matrix_status.json'
    execution_provenance=None
    if matrix_status_path.is_file():
        # A live driver's status can change after this report returns. Preserve
        # the actual observed bytes instead of citing a mutable file's old hash.
        observed=matrix_status_path.read_bytes();snapshot_path=out/'MATRIX_EXECUTION_AT_REPORT.json'
        snapshot_path.write_bytes(observed);state=json.loads(observed)
        execution_provenance={'path':str(snapshot_path),'sha256':sha256(snapshot_path),
            'observed_source':str(matrix_status_path),'observed_status':state['status'],
            'reuse_provenance':state.get('reuse_provenance')}
    decision.update(status='MEASURED_AWAITING_AUDIT' if all(r['md_status']=='NVT_STABLE' and r['benchmark_measured'] for r in records) else 'PARTIAL',
        protocol_sha256=frozen['protocol_sha256'],generated_utc=utc(),generating_command=command,
        source_sha256=sha256(__file__),evidence=sources,application_validated=False,
        prior_engineering_attempts=p.get('prior_engineering_attempts',[]),
        matrix_execution_provenance=execution_provenance,
        interpretation='Accuracy and physics differ between families. Eligibility and performance do not certify a common physical Hamiltonian or independent generalization.')
    (out/'MODEL_SELECTION.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
    write_csv(out/'NUMERICAL_QUALIFICATION.csv',numerical);write_csv(out/'MD_STABILITY.csv',stability)
    write_csv(out/'PERFORMANCE_BENCHMARK.csv',performance);write_csv(out/'WATER_RDF_WITH_UNCERTAINTY.csv',rdf_rows)
    flat=[{key:value for key,value in row.items() if not isinstance(value,(dict,list))} for row in records]
    for row in flat:row['pareto_nondominated']=row['candidate_id'] in decision['pareto_candidate_ids']
    write_csv(out/'PARETO_CANDIDATES.csv',flat)
    capabilities={'generated_utc':utc(),'protocol_sha256':frozen['protocol_sha256'],
        'frozen_design_sha256':frozen['candidate_inventory_sha256'],
        'candidates':[{**candidate,'qualification':records[i]} for i,candidate in enumerate(candidates)],
        'policy':'Dynamic actual checkpoint/evidence inventory; immutable initial design remains in frozen/CANDIDATE_CAPABILITIES.json'}
    (out/'CANDIDATE_CAPABILITIES.json').write_text(json.dumps(capabilities,indent=2,allow_nan=False)+'\n')
    write_csv(out/'CANDIDATE_MATRIX.csv',[{key:row.get(key) for key in ['candidate_id','classification','runnable','model_sha256','model_bytes',
        'physics_fingerprint','numerical_status','md_status','property_status','eligibility','scientific_eligibility','reason']} for row in records])
    lines=['# P6 current model selection','',f'Status: {decision["status"]}. Application validated: NO.',
           f'Scientific selection: **{decision["scientific_selection"]}**.',
           f'Engineering fastest (192atoms): {decision["engineering_fastest"] or "PENDING"}.',
           '', 'Scientific tolerances and matching property reference remain unspecified. Conditional frame bootstrap does not establish independent generalization.',
           '', '|Candidate|Class|Eligibility|Reason|','|---|---|---|---|']
    lines += [f'|{r["candidate_id"]}|{r["classification"]}|{r["eligibility"]}|{r["reason"]}|' for r in records]
    lines += ['',f'Generating command: `{command}`.',f'Protocol SHA256: {frozen["protocol_sha256"]}.',
              'Read MODEL_SELECTION.json and underlying run files for actual measurements, uncertainty, exclusions and complete provenance. No completion gate is inferred from this export.']
    if p.get('prior_engineering_attempts'):
        lines += ['', 'Prior trial failures remain preserved in INITIAL_STATE_DIAGNOSTIC.json and the referenced immutable matrix. This comparison uses the explicitly frozen common initial-coordinate preparation; no guard or numerical threshold was relaxed.']
    (out/'MODEL_SELECTION.md').write_text('\n'.join(lines)+'\n')
    measured=[r for r in records if r.get('benchmark_measured')]
    if measured:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9,6))
        offsets={'C0':(6,-27),'C1':(-8,12),'C2':(-4,12),'C3':(-4,12),'C4':(-8,13),'C5':(9,-29)}
        for row in measured:
            mark='x' if row['eligibility'].startswith('REJECT') else 'o'
            x=row['total_force_RMSE_eV_A']*1000;y=row['MD_seconds_per_step']
            low,high=row['energy_force_uncertainty']['CI95_percentile']['force_components_eV_per_A']['RMSE']
            ax.errorbar(x,y,xerr=[[max(0,x-low*1000)],[max(0,high*1000-x)]],
                yerr=[[max(0,y-1/row['steps_per_s_max'])],[max(0,1/row['steps_per_s_min']-y)]],fmt=mark,capsize=3)
            status=('rejected' if row['eligibility'].startswith('REJECT') else
                    'RDF exploratory' if row.get('property_status')=='EXPLORATORY_PROPERTY_ONLY' else
                    'RDF validated' if row.get('property_status')=='PROPERTY_VALIDATED' else 'RDF pending')
            ax.annotate(row['candidate_id']+'\n'+status,(x,y),xytext=offsets.get(row['candidate_id'],(6,10)),
                        textcoords='offset points',fontsize=8)
        ax.set(xlabel='Validation total force component RMSE (meV/Angstrom)',ylabel='Measured full MD seconds/step (192 atoms)',yscale='log',
               title='P6 application cost; scientific eligibility not established\nHorizontal: conditional frame 95% CI; vertical: 3-repeat timing range')
        fig.tight_layout();fig.savefig(out/'PARETO_FIGURE.png',dpi=180);plt.close(fig)
    return decision
