"""Reader-oriented reports rendered only from measured run artifacts."""
import json
from pathlib import Path
import numpy as np


def read_optional(path):
    return json.loads(Path(path).read_text()) if path and Path(path).is_file() else {}


def number(value):
    return f'{value:.6g}' if isinstance(value,(int,float)) else 'not recorded'


def potential_passport(name,evidence,audit):
    artifact=read_optional(evidence.get('artifact'))
    metadata=artifact.get('metadata',{})
    manifest=read_optional(metadata.get('config',{}).get('manifest'))
    provenance=manifest.get('provenance',{})
    evaluation=read_optional(evidence.get('evaluation'))
    numeric=read_optional(evidence.get('numerical'))
    md=read_optional(evidence.get('md'))
    benchmark=read_optional(evidence.get('benchmark'))
    role=evaluation.get('role','not available')
    metrics=evaluation.get('metrics',{})
    backend=artifact.get('backend',name)
    lines=[f'# Potential Passport: {name}', '',
           f"Evidence status: {'PASS' if audit.get('pass') else 'PARTIAL'}. **NO_VALIDATED_PRODUCTION_POTENTIAL.**", '',
           '## Domain and reference', '',
           'Neutral, fully periodic H/O water. Other compositions, charges, boundary conditions, reactive chemistry and transferability are unvalidated.', '',
           f"Reference method: {provenance.get('reference_method','not recorded')}; dispersion: {provenance.get('dispersion','not recorded')}.",
           f"Electronic code: {provenance.get('dft_code','not recorded')}. Spin: {provenance.get('spin_assumption','not recorded')}.",
           f"Source: {provenance.get('source','not recorded')} at {provenance.get('source_commit','not recorded')}.", '',
           'Unknown trajectory groups permit exploratory frame prediction only. Non-overlapping IDs do not establish independent-trajectory generalization.', '',
           f"Model SHA256: `{audit.get('model_sha256','not available')}`.",
           f"Manifest SHA256: `{audit.get('manifest_sha256','not available')}`.", '',
           '## Numerical correctness', '',
           f"Numerical check status: {numeric.get('status','not executed')}.",
           f"Floating precision: {numeric.get('precision','not recorded')}.",
           f"Stress/virial: {numeric.get('stress','not tested')}.", '',
           '| Check | Energy residual (eV) | Maximum force residual (eV/Å) |',
           '|---|---:|---:|']
    for check,row in numeric.get('symmetries',{}).items():
        lines.append(f"| {check} | {number(row.get('energy_abs_eV'))} | {number(row.get('force_max_abs_eV_per_A'))} |")
    lines+=['', '| FD displacement (Å) | Maximum force residual (eV/Å) |', '|---:|---:|']
    for row in numeric.get('finite_difference',[]):
        lines.append(f"| {number(row.get('displacement_A'))} | {number(row.get('max_abs_eV_per_A'))} |")
    lines+=['',f"Recorded FD tolerance: {number(numeric.get('finite_difference_tolerance_eV_per_A'))} eV/Å.",
            'Tolerances and raw residuals are retained in numerical.json. Passing numerical tests does not establish physical accuracy.']
    if numeric.get('neutrality'):lines+=['', 'Native charge-neutrality evidence: `'+json.dumps(numeric['neutrality'])+'`.']
    lines+=['', '## DFT-reference accuracy', '',
            f"Prediction role: **{role}**, configurations: {metrics.get('configurations','not available')}, atoms: {metrics.get('atoms','not available')}.",
            'Final holdout used: '+str(evaluation.get('final_holdout',False))+'. A validation-only result is not a final benchmark.', '',
            '| Error quantity | MAE | RMSE |', '|---|---:|---:|']
    for key in ['energy_eV_per_configuration','energy_eV_per_atom','force_components_eV_per_A','force_vectors_eV_per_A']:
        row=metrics.get(key,{})
        lines.append(f"| {key} | {number(row.get('MAE'))} | {number(row.get('RMSE'))} |")
    lines+=['', 'Energies are restored to the original reference gauge. The fixed-composition offset was fitted only to training records.', '',
            '## Experimental and physical-property validation', '',
            '**None established.** No application-specific acceptance criteria, independent experimental property comparison or adequate equilibrium sampling has passed.',
            'Short O–O/O–H/H–H RDFs are diagnostics with block-error estimates, not validated liquid-water properties. Diffusion, dielectric response and phase behavior are untested.', '',
            '## MD and simulation throughput', '',
            f"Engine: {md.get('engine','not executed')}; GPU: {md.get('gpu_device','not recorded')}.",
            f"Timestep: {number(md.get('timestep_fs'))} fs; thermostat: {md.get('thermostat','not recorded')}; equilibration: {md.get('equilibration_steps','not recorded')} steps.",
            f"Measured drift: {number(md.get('drift_eV_per_atom_per_ps'))} eV/atom/ps.",
            f"Minimum distance: {number(md.get('minimum_distance_A'))} Å; maximum force: {number(md.get('max_force_eV_per_A',md.get('max_sampled_force_eV_per_A')))} eV/Å."]
    repeats=benchmark.get('md_repeats',[])
    if repeats:
        rates=np.array([row['steps_per_s'] for row in repeats])
        lines+=['',f"Measured MD scope below: {number(float(rates.mean()))} steps/s, repeat SD {number(float(rates.std(ddof=1)))} over {len(rates)} measurements.",
                f"Warmup: {benchmark.get('warmup_steps','not recorded')} MD steps.",
                f"Timing scope: {repeats[0].get('timing_scope','not recorded')}."]
        if all('native_process_steps_per_s' in row for row in repeats):
            process_rates=np.array([row['native_process_steps_per_s'] for row in repeats])
            lines += [f"Whole native process: {number(float(process_rates.mean()))} steps/s, repeat SD {number(float(process_rates.std(ddof=1)))}.",
                      f"Process timing scope: {repeats[0]['native_process_timing_scope']}."]
    else:lines+=['', 'Repeated post-warmup MD benchmark: not available.']
    lines+=['',f"Neighbor policy: {benchmark.get('neighbor_policy','not recorded')}.",
            f"Physics: {benchmark.get('physics','local model' if backend!='qnep' else 'native learned-charge Ewald')}.",
            'Cross-engine measurements are application throughput, not intrinsic model speedups. Calculator timing includes adapter and neighbor-build overhead.', '',
            '## Training and reproducibility', '',
            f"Process wall time: {number(metadata.get('execution',{}).get('elapsed_s'))} s.",
            'Configuration: `'+json.dumps(metadata.get('config',{}),sort_keys=True)+'`.',
            'Original commands, checkpoint identities and logs accompany the bundle. Runtime dependencies and source identity are locked separately.', '',
            '## Licensing and exclusions', '',
            'Wrapper code: MIT. MACE code: MIT; GPUMD source: LGPL-3.0-or-later with upstream notices. No foundation weights or teacher predictions used.',
            'Reference-data and derived-model redistribution conditions remain unresolved. This local research bundle is not authorization to publish. Raw/normalized reference structures are excluded.',
            'No production, charged-system, electrolyte, biomolecular or experimental-property claim is made.']
    if audit.get('problems'):lines+=['', 'Incomplete or failed evidence:']+['- '+problem for problem in audit['problems']]
    return '\n'.join(lines)+'\n'


def comparison_report(evidence,audits,status):
    lines=['# Measured model comparison','',status+'. **NO_VALIDATED_PRODUCTION_POTENTIAL.**','',
           '## Numerical correctness','',
           'Applicable symmetry, replication and finite-difference results are recorded per model. A missing or failed check prevents that candidate from passing its audit.','',
           '## DFT-reference accuracy','',
           '| Candidate | Verified family | Evaluation role | Energy RMSE (eV/atom) | Force component RMSE (eV/Å) |',
           '|---|---|---|---:|---:|']
    for name,entry in evidence['candidates'].items():
        e=read_optional(entry.get('evaluation'));m=e.get('metrics',{})
        lines.append(f"| {name} | {audits[name].get('backend','unverified')} | {e.get('role','not available')} | {number(m.get('energy_eV_per_atom',{}).get('RMSE'))} | {number(m.get('force_components_eV_per_A',{}).get('RMSE'))} |")
    lines+=['','Training labels/reference and frozen splits must match for paired local-versus-long-range conclusions. Optimization effort and architecture may differ; all configs remain visible.','',
            '## Experimental and physical-property validation','',
            'Not established. No agreement with experiment, transferability or production acceptance follows from these E/F errors or short NVE runs.','',
            '## Simulation throughput','',
            '| Candidate | Engine | Mean full MD steps/s | Repeat SD | Repeats |', '|---|---|---:|---:|---:|']
    for name,entry in evidence['candidates'].items():
        b=read_optional(entry.get('benchmark'));rows=b.get('md_repeats',[])
        rates=np.array([row['steps_per_s'] for row in rows])
        mean=float(rates.mean()) if len(rates) else None
        sd=float(rates.std(ddof=1)) if len(rates)>1 else None
        lines.append(f"| {name} | {rows[0].get('engine','not recorded') if rows else 'not measured'} | {number(mean)} | {number(sd)} | {len(rates)} |")
    lines+=['','These are cross-engine application measurements. ASE integration/safety/trajectory handling differs from native GPUMD. Native long-range runs compute additional physics. No intrinsic model speed ratio is asserted.','',
            'Per-candidate passports and machine-readable reports contain units, sample sizes, precision, warmup, neighbor policy, timing scope, stability, licensing and exclusions.']
    return '\n'.join(lines)+'\n'
