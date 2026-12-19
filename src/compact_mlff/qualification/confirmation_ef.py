"""Evaluate the sealed checkpoint on one audited E/F dataset."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml
from ase import Atoms
from ase.io import read

from compact_mlff.data.schema import Record
from compact_mlff.data.split import sha256
from compact_mlff.evaluation.metrics import error_metrics
from compact_mlff.evaluation.water_dynamics import atomic_json
from compact_mlff.qualification.confirmation import (
    canonical_exclusions, check_reference_role, claim_confirmation_access, verify_seal,
)
from compact_mlff.qualification.protocol import positive
from compact_mlff.resources import utc
from compact_mlff.workflow.runner import load_artifact


ORIGINAL_GAUGE_FORMAT = 'extxyz_original_eV_eV_per_A'
ASSESSMENT_METRICS = ('energy_RMSE_meV_atom', 'force_component_RMSE_meV_A')


def reviewed_metric_policy(protocol, group_count):
    rule = protocol['criteria'].get('EF_uncertainty_and_high_force_rule')
    if not isinstance(rule, dict):
        raise ValueError('Independent E/F requires an approved uncertainty and high-force rule')
    method = rule['method']
    if method == 'group_percentile_bootstrap':
        groups = rule['minimum_groups']
        if (type(groups) is not int or groups < 2 or type(rule['resamples']) is not int
                or rule['resamples'] < 2 or type(rule['seed']) is not int or rule['seed'] < 0
                or not positive(rule['family_alpha']) or rule['family_alpha'] >= 1):
            raise ValueError('Invalid approved E/F group bootstrap settings')
        if group_count < groups:
            raise ValueError('Audited E/F dataset lacks the approved number of independent groups')
    elif (method != 'point_estimate_only'
          or any(protocol['metric_comparison_rules'].get(key) != 'point_estimate'
                 for key in ASSESSMENT_METRICS)):
        raise ValueError('E/F method is incompatible with the approved decision rule')
    high = rule['high_force']
    if (not positive(high['reference_force_vector_cutoff_eV_A'])
            or any(type(high[k]) is not int or high[k] < 0
                   for k in ('minimum_configurations', 'minimum_groups'))
            or high['minimum_groups'] > group_count):
        raise ValueError('Invalid approved E/F high-force coverage rule')
    return rule


def error_groups(records, predictions, force_cutoff):
    """Reduce errors to group sums and counts while retaining every frame."""
    groups = {}
    high_force = np.zeros(4, dtype=float)
    high_groups = set()
    for record, energy, forces in zip(records, predictions.energies_eV, predictions.forces_eV_per_A, strict=True):
        n = len(record.atoms)
        force_error = np.asarray(forces) - record.forces_eV_per_A
        stats = np.array([(((energy - record.energy_eV) / n) * 1000) ** 2, 1,
                          np.square(force_error * 1000).sum(), force_error.size])
        if record.group_id not in groups:
            groups[record.group_id] = np.zeros(4, dtype=float)
        groups[record.group_id] += stats
        if np.max(np.linalg.norm(record.forces_eV_per_A, axis=1)) >= force_cutoff:
            high_force += stats
            high_groups.add(record.group_id)
    return np.stack(list(groups.values())), high_force, len(high_groups)


def approved_error_assessment(records, predictions, metrics, rule):
    high_rule = rule['high_force']
    cutoff = high_rule['reference_force_vector_cutoff_eV_A']
    groups, high, high_groups = error_groups(records, predictions, cutoff)
    if not np.isfinite(groups).all() or not np.isfinite(high).all():
        raise ValueError('Nonfinite group error sums')
    points = (1000 * metrics['energy_eV_per_atom']['RMSE'],
              1000 * metrics['force_components_eV_per_A']['RMSE'])
    measurement = {key: dict(point=value, lower=None, upper=None)
                   for key, value in zip(ASSESSMENT_METRICS, points, strict=True)}
    uncertainty = dict(method=rule['method'], groups=len(groups), status='POINT_ESTIMATES_ONLY')
    if rule['method'] == 'group_percentile_bootstrap':
        rng = np.random.default_rng(rule['seed'])
        draws = np.empty((rule['resamples'], 2))
        # Each draw resamples complete audited groups and recomputes pooled RMSE.
        for begin in range(0, len(draws), 256):
            end = min(begin + 256, len(draws))
            ids = rng.integers(len(groups), size=(end - begin, len(groups)))
            totals = groups[ids].sum(axis=1)
            draws[begin:end] = np.sqrt(totals[:, (0, 2)] / totals[:, (1, 3)])
        tail = rule['family_alpha'] / (2 * len(ASSESSMENT_METRICS))
        if not np.isfinite(draws).all():
            raise ValueError('Nonfinite group resampling estimates')
        limits = np.quantile(draws, [tail, 1 - tail], axis=0)
        for i, estimate in enumerate(measurement.values()):
            if np.ptp(draws[:, i]) > 0:
                estimate.update(lower=min(estimate['point'], float(limits[0, i])),
                                upper=max(estimate['point'], float(limits[1, i])))
        uncertainty.update(status='CONDITIONAL_GROUP_BOOTSTRAP',
                           family_alpha=rule['family_alpha'], resamples=len(draws), seed=rule['seed'],
                           assumptions='Approximate percentile intervals with Bonferroni adjustment across E/F; audited groups treated as independent and representative')
    coverage = int(high[1]) >= high_rule['minimum_configurations'] and high_groups >= high_rule['minimum_groups']
    stratum = dict(status='COVERAGE_MET' if coverage else 'INSUFFICIENT_COVERAGE',
                   membership='At least one reference atom force norm reaches cutoff',
                   reference_force_vector_cutoff_eV_A=cutoff, configurations=int(high[1]), groups=high_groups,
                   force_components=int(high[3]), energy_RMSE_meV_atom=None, force_component_RMSE_meV_A=None)
    if high[1] > 0:
        stratum.update(energy_RMSE_meV_atom=float(np.sqrt(high[0] / high[1])),
                       force_component_RMSE_meV_A=float(np.sqrt(high[2] / high[3])))
    return dict(rule=rule, measurements=measurement, uncertainty=uncertainty, high_force=stratum)


def _read_original_gauge(data, manifest):
    frames = read(io.StringIO(data.decode('utf-8')), index=':', format='extxyz')
    records = []
    for atoms in frames:
        if len(atoms) != 192:
            raise ValueError('Expected 192-atom confirmation configurations')
        frame_id = atoms.info['config_id']
        group_id = atoms.info.get('group_id')
        if not isinstance(group_id, str) or not group_id:
            raise ValueError('Confirmation configuration is missing its audited group ID')
        energy = atoms.get_potential_energy()
        forces = atoms.arrays['force'].copy()
        geometry = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc,
                         info={'config_id': frame_id})
        record = Record(frame_id, geometry, float(energy), forces, group_id)
        record.validate()
        records.append(record)
    if ([record.id for record in records] != manifest['configuration_ids']
            or [record.group_id for record in records] != manifest['configuration_group_ids']):
        raise ValueError('Confirmation configuration identities, order or groups differ from the audited manifest')
    return records


def _predict(artifact, records):
    if artifact.backend == 'mace':
        from compact_mlff.backends.mace import MACEBackend
        return MACEBackend().predict(records, artifact)
    from compact_mlff.backends.nep import NEPBackend
    return NEPBackend().predict(records, artifact)


def evaluate_confirmation(seal_path, output, *, device):
    """Record original-gauge metrics without issuing a scientific acceptance decision."""
    seal = verify_seal(seal_path)
    protocol = yaml.safe_load(Path(seal['protocol']).read_text())
    if protocol.get('independent_EF_evaluator_sha256') != sha256(__file__):
        raise ValueError('E/F evaluator source differs from the approved protocol')
    reference_path = Path(seal['reference_manifest'])
    prior_ids, prior_digests = canonical_exclusions()
    manifest = check_reference_role(json.loads(reference_path.read_text()), prior_ids)
    if manifest['data_sha256'] in prior_digests:
        raise ValueError('A prior dataset cannot serve as P7 confirmation')
    if manifest.get('data_format') != ORIGINAL_GAUGE_FORMAT:
        raise ValueError('Confirmation requires the audited original-gauge ExtXYZ export')
    groups = manifest.get('configuration_group_ids')
    if (not isinstance(groups, list) or len(groups) != len(manifest['configuration_ids'])
            or not all(isinstance(group, str) and group for group in groups)):
        raise ValueError('Confirmation requires one audited group ID per configuration')
    rule = reviewed_metric_policy(protocol, len(set(groups)))
    path = reference_path.parent / manifest['data_path']
    if not path.is_file():
        raise ValueError('Audited confirmation export is unavailable')
    artifact = load_artifact(seal['artifact'])
    if artifact.metadata.get('residual'):
        raise ValueError('This executor requires a complete primary potential')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    claim = claim_confirmation_access(seal_path)
    result = dict(access=claim, device=device, metric_scope='Independent E/F errors in original gauge',
                  source_sha256=sha256(__file__), application_validated=False)
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != claim['data_sha256']:
            raise ValueError('Confirmation labels differ from the audited manifest')
        records = _read_original_gauge(payload, manifest)
        predictions = _predict(artifact, records)
        metrics = error_metrics(records, predictions)
        assessment = approved_error_assessment(records, predictions, metrics, rule)
        result.update(status='EF_MEASURED', metrics=metrics, groups=len(set(groups)),
                      error_assessment=assessment,
                      energy_RMSE_meV_atom=1000 * metrics['energy_eV_per_atom']['RMSE'],
                      force_component_RMSE_meV_A=1000 * metrics['force_components_eV_per_A']['RMSE'])
    except Exception as exc:
        # Avoid echoing private label data in exception details from parsers.
        result.update(status='EF_ATTEMPT_FAILED', failure_type=type(exc).__name__, finished_utc=utc())
        atomic_json(output / 'EF_CONFIRMATION.json', result)
        raise RuntimeError('E/F confirmation failed after the one-time access claim') from None
    result['finished_utc'] = utc()
    atomic_json(output / 'EF_CONFIRMATION.json', result)
    return result
