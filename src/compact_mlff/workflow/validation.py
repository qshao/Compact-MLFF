"""Validation-structure MD and repeated timing shared by scripts and the CLI."""
import csv
import json
from pathlib import Path
from compact_mlff.workflow.runner import load_artifact,records_for_role
from compact_mlff.evaluation.throughput import calculator_benchmark,neighbor_policy
from compact_mlff.evaluation.md import run_mace_md,run_nep_md
from compact_mlff.resources import gpu_serialized


def _validation_job(artifact_path, config, purpose):
    artifact = load_artifact(artifact_path)
    if artifact.metadata.get('residual'):
        raise ValueError(f'Residual student requires its matching composed physics for {purpose}')
    manifest = json.loads(Path(artifact.metadata['config']['manifest']).read_text())
    backend = 'mace' if artifact.backend == 'mace' else 'nep'
    records = records_for_role(manifest, backend, 'valid')
    # Choose a validation box near the documented liquid density, avoiding compressed extremes.
    record = min(records, key=lambda row: abs(row.atoms.get_volume() - 12.42**3))
    protocol = {**config['validation'], 'starting_configuration_id': record.id,
                'starting_role': 'validation', 'ensemble': 'NVE', 'thermostat': None,
                'equilibration_steps': 0}
    return artifact, backend, record, protocol


@gpu_serialized
def run_md_artifact(artifact_path,config,output):
    artifact, backend, record, protocol = _validation_job(artifact_path, config, 'MD')
    run_md = run_mace_md if backend == 'mace' else run_nep_md
    return run_md(artifact, record.atoms, protocol, output)


@gpu_serialized
def benchmark_artifact(artifact_path,config,output):
    artifact, backend, record, protocol = _validation_job(artifact_path, config, 'benchmarking')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    if backend=='mace':
        from mace.calculators import MACECalculator
        calc=MACECalculator(model_paths=str(artifact.model_path),device='cuda',default_dtype='float64')
    else:
        from compact_mlff.backends.nep import create_calculator
        calc = create_calculator(artifact)
    calculator=calculator_benchmark(record.atoms,calc,backend,calls=10,repeats=3,warmup=3)
    (out/'calculator_benchmark.json').write_text(json.dumps(calculator,indent=2)+'\n')
    run_md=run_mace_md if backend=='mace' else run_nep_md
    # A separate full-MD warmup run is preserved but excluded from repeated timing.
    run_md(artifact,record.atoms,{**protocol,'nve_steps':20},out/'md_warmup')
    repeated=[]
    for i in range(3):
        repeated.append(run_md(artifact,record.atoms,protocol,out/f'md_repeat_{i+1}'))
    from compact_mlff.data.split import sha256
    report={'model_sha256':sha256(artifact.model_path),'backend':artifact.backend,'atom_count':len(record.atoms),'protocol':protocol,
            'calculator':calculator,'md_repeats':repeated,'warmup_steps':20,
            'physics':artifact.metadata.get('long_range',{}).get('physics') or ('native Ewald charge term' if artifact.backend=='qnep' else 'local model; no added corrections'),
            'precision':'fp64 MACE; native NEP mixed fp32 descriptor/fp64 MD',
            'neighbor_policy':neighbor_policy(record.atoms,artifact.backend,artifact.metadata['config']['cutoff_A']),
            'comparison':'Cross-engine application throughput; no intrinsic model speedup claim'}
    (out/'speed_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    with open(out/'speed_benchmark.csv','w') as handle:
        writer=csv.DictWriter(handle,fieldnames=['backend','engine','repeat','atoms','timestep_fs','steps_per_s','atom_steps_per_s','timing_scope','native_process_steps_per_s'])
        writer.writeheader()
        for i,row in enumerate(repeated):
            writer.writerow({'backend':artifact.backend,'engine':row['engine'],'repeat':i+1,'atoms':len(record.atoms),
                             'timestep_fs':protocol['timestep_fs'],'steps_per_s':row['steps_per_s'],
                             'atom_steps_per_s':row['atom_steps_per_s'],
                             'timing_scope':row['timing_scope'],
                             'native_process_steps_per_s':row.get('native_process_steps_per_s')})
    return {'status':'PASS','benchmark':str(out/'speed_benchmark.json')}
