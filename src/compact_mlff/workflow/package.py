"""Local evidence bundle with conservative release gates; never publishes."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from compact_mlff.data.split import sha256
from .runner import load_artifact


from .audit import audit_candidate
from .reports import potential_passport,comparison_report
from .bundle import copy_md,copy_training,copy_files,bundle_inventory


def release_gates(audits):
    """Gate on verified model families, never on caller-provided dictionary labels."""
    g1=all(audits.get(name,{}).get('pass',False) and audits[name].get('backend')==name
           and audits[name].get('model_family',name)==name
           for name in ['mace','nep'])
    g1=g1 and audits['mace']['manifest_sha256']==audits['nep']['manifest_sha256']
    paired=(audits.get('qnep',{}).get('pass',False)
            and audits['qnep'].get('backend')=='qnep'
            and audits.get('nep',{}).get('pass',False)
            and audits['nep'].get('backend')=='nep'
            and audits['qnep']['manifest_sha256']==audits['nep']['manifest_sha256'])
    return g1,g1 and paired


def package_release(evidence_file,destination,backend=None):
    """Evidence JSON: candidates keyed mace/nep/qnep, each containing five paths."""
    evidence=json.loads(Path(evidence_file).read_text())
    if backend is not None:
        selected={name:item for name,item in evidence['candidates'].items()
                  if load_artifact(item['artifact']).backend==backend}
        if not selected:raise ValueError(f'No completed {backend} artifact in supplied evidence')
        evidence={**evidence,'candidates':selected,'selected_backend':backend}
    audits={name:audit_candidate(candidate) for name,candidate in evidence['candidates'].items()}
    g1,g2=release_gates(audits)
    status='G1+G2 RESEARCH_PLATFORM' if g2 else 'G1 BASELINE_PASS (baseline-only)' if g1 else 'PARTIAL'
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    (out/'audit.json').write_text(json.dumps({'status':status,'G1':g1,'G2':g2,'G3':False,
                                             'candidates':audits},indent=2)+'\n')
    for name,candidate in evidence['candidates'].items():
        folder=out/name;folder.mkdir()
        (folder/'POTENTIAL_PASSPORT.md').write_text(potential_passport(name,candidate,audits[name]))
        for role,path in candidate.items():
            source=Path(path)
            if source.is_file():
                shutil.copyfile(source,folder/f'{role}{source.suffix}')
        if 'model_path' in audits[name]:
            model=Path(audits[name]['model_path']);shutil.copyfile(model,folder/model.name)
            # Manifest describes source hashes/roles. Do not copy reference structures.
            shutil.copyfile(audits[name]['manifest_path'],folder/'dataset_manifest.json')
            artifact=load_artifact(candidate['artifact'])
            copy_training(artifact,folder/'training')
        evaluation=candidate.get('evaluation')
        if evaluation and Path(evaluation).is_file():
            copy_files(Path(evaluation).parent,folder,['predictions.npz'])
        md=candidate.get('md')
        if md and Path(md).is_file():copy_md(Path(md).parent,folder/'md')
        benchmark=candidate.get('benchmark')
        if benchmark and Path(benchmark).is_file():
            parent=Path(benchmark).parent
            copy_files(parent,folder/'benchmark',['speed_benchmark.json','speed_benchmark.csv','calculator_benchmark.json'])
            for run in ['md_warmup','md_repeat_1','md_repeat_2','md_repeat_3']:
                if (parent/run).is_dir():copy_md(parent/run,folder/'benchmark'/run)
    from compact_mlff.project import project_root
    root=project_root()
    source_dir=out/'source';source_dir.mkdir()
    sources=[]
    for sub in ['src','tests','scripts','configs','examples']:
        for p in (root/sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and not any(part.endswith('.egg-info') for part in p.parts):
                target=source_dir/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(p,target);sources.append((str(p.relative_to(root)),sha256(p)))
    for name in ['pyproject.toml','README.md','LICENSE','REPRODUCE.md','requirements.portable.lock','requirements.les.lock','requirements.references.lock','requirements.physics.lock','requirements.physics.openmm.lock','build-constraints.lock','AGENTS.md','UPSTREAM_LOCK.md','codex_compact_mlff_spec_v1_2.md','.gitignore']:
        if name in ['requirements.physics.lock','requirements.physics.openmm.lock'] and not (root/name).is_file():
            continue
        shutil.copyfile(root/name,source_dir/name);sources.append((name,sha256(root/name)))
    shutil.copytree(root/'docs',source_dir/'docs')
    for path in (root/'docs').rglob('*'):
        if path.is_file():sources.append((str(path.relative_to(root)),sha256(path)))
    lock=root/'runs/p0/requirements.lock.txt'
    if lock.is_file():shutil.copyfile(lock,out/'requirements.lock.txt')
    licenses=root/'runs/p0/dependency_licenses.json'
    if licenses.is_file():shutil.copyfile(licenses,out/'dependency_licenses.json')
    environment=root/'runs/p0/environment_report.json'
    if environment.is_file():shutil.copyfile(environment,out/'environment_report.json')
    toolchain=root/'runs/p0/compiler_runtime_report.json'
    if toolchain.is_file():shutil.copyfile(toolchain,out/'compiler_runtime_report.json')
    capabilities=root/'runs/p0/capabilities.json'
    if capabilities.is_file():shutil.copyfile(capabilities,out/'initial_capabilities.json')
    for name in ['gpumd_official_smoke','mace_gpu_smoke','qnep_official_capability']:
        probe=root/'runs/p0'/name
        if probe.is_dir():
            copy_files(probe,out/'upstream_checks'/name,
                       ['command.json','stdout.log','progress.jsonl','junit.xml'])
    figures=evidence.get('figures')
    if figures:
        copy_files(figures,out/'figures',
                   ['accuracy_stability_rdf.png','accuracy_stability_rdf.svg','figure_manifest.json'])
    reproduction=evidence.get('reproducibility')
    if reproduction:
        copy_files(reproduction,out/'reproducibility',
                   ['environment_report.json','pip_check.log','wheel_cpu_tests.log',
                    'mace_reproduction.json','nep_reproduction.json','qnep_reproduction.json',
                    'module_hashes.json','reproduction_manifest.json'])
        for name in ['mace_execution','nep_execution','qnep_execution',
                     'wheel_build_execution','wheel_install_execution',
                     'cpu_tests_execution','pip_check_execution']:
            if (Path(reproduction)/name).is_dir():
                copy_files(Path(reproduction)/name,out/'reproducibility'/name,
                           ['command.json','stdout.log','progress.jsonl'])
        for wheel in Path(reproduction).glob('compact_mlff-*.whl'):
            shutil.copyfile(wheel,out/'reproducibility'/wheel.name)
    code_hash=hashlib.sha256(json.dumps(sorted(sources)).encode()).hexdigest()
    source_lock={'git_commit':None,'reason':'No matching tested source snapshot supplied',
                 'source_tree_sha256':code_hash,'files':sources}
    if evidence.get('source_snapshot'):
        snapshot_path=Path(evidence['source_snapshot'])
        snapshot=json.loads(snapshot_path.read_text())
        if (snapshot.get('test_returncode')!=0
            or sorted(map(tuple,snapshot.get('files',[])))!=sorted(sources)):
            raise ValueError('Tested snapshot does not match delivered source')
        repository=Path(snapshot['source'])
        def git(*args):
            return subprocess.check_output(['git','-C',str(repository),*args],text=True).strip()
        commit=git('rev-parse','HEAD')
        if commit!=snapshot['git_commit'] or git('status','--porcelain'):
            raise ValueError('Tested source repository changed')
        for name,digest in sources:
            if sha256(repository/name)!=digest:
                raise ValueError(f'Tested source content changed: {name}')
        bundle=snapshot_path.parent/'source.bundle'
        if sha256(bundle)!=snapshot['bundle_sha256']:
            raise ValueError('Tested Git bundle changed')
        shutil.copyfile(bundle,out/'source.bundle')
        shutil.copyfile(snapshot_path,out/'tested_source_snapshot.json')
        shutil.copyfile(snapshot_path.parent/'tests.log',out/'tested_source_tests.log')
        source_lock.update(git_commit=commit,reason='Independent local source checkout tested before packaging')
    (out/'source_lock.json').write_text(json.dumps(source_lock,indent=2)+'\n')
    passport=f'''# Potential Passport\n\nStatus: {status}.\n\nDomain: neutral fully periodic H/O water only. Reference methods, labels and\nconventions are recorded in each candidate's verified manifest and passport. Unknown trajectory grouping; final frame holdout\nis exploratory. Exact electronic code version/spin records unknown.\n\nG1: {g1}; G2: {g2}; G3: False. **NO_VALIDATED_PRODUCTION_POTENTIAL.**\n\nActual per-candidate E/F metrics, numerical checks, MD drift and throughput:\nsee audit.json and copied reports. Short RDFs are debugging diagnostics, not\nvalidated physical properties. No experimental diffusion, dielectric response,\nphase behavior, reactive chemistry, charged systems or transferability validated.\n\nLicensing: MACE code MIT; GPUMD source LGPL-3.0-or-later with upstream notices.\nReference-data and derived-model redistribution rights require separate review;\nthis is a local bundle, not authorization to publish. No raw/normalized reference\nstructures are included. Source retrieval/conversion recipes are in source/scripts.\n'''
    (out/'POTENTIAL_PASSPORT.md').write_text(passport)
    (out/'COMPARISON.md').write_text(comparison_report(evidence,audits,status))
    (out/'FINAL_STATUS.md').write_text(f'# Release status\n\n{status}\n\nG1={g1}, G2={g2}, G3=False.\nSee audit.json for missing/failed evidence.\n')
    (out/'REPRODUCE.md').write_text((root/'REPRODUCE.md').read_text())
    shutil.copyfile(evidence_file,out/'original_evidence.json')
    (out/'included_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    bundle_inventory(out)
    return {'status':status,'G1':g1,'G2':g2,'G3':False,'directory':str(out)}
