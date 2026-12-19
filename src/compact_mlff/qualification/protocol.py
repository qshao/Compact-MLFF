"""P7 protocol checks: preparation is permitted; missing science fails closed."""
import json
import math
from pathlib import Path
import yaml

from compact_mlff.data.split import sha256


def positive(value):
    return (type(value) in (int, float) and math.isfinite(value) and value > 0)


def confirmation_blockers(protocol, approval=None):
    missing = []
    if not approval or approval.get('status') != 'APPROVED':
        missing.append('Human scientific approval is missing')
    else:
        for name in ('approved_by', 'approved_at_utc', 'approved_protocol_content_sha256', 'decision_evidence'):
            if not approval.get(name):
                missing.append('Approval field missing: ' + name)
    refs = protocol.get('references', {})
    for name in ('independent_EF_manifest', 'structural_reference_manifest', 'target_basis'):
        if not refs.get(name):
            missing.append('Reference input missing: ' + name)
    criteria = protocol.get('criteria', {})
    for name in ('total_energy_RMSE_meV_per_atom', 'force_component_RMSE_meV_per_A',
                 'NVE_drift_eV_per_atom_per_ps', 'NVE_duration_ps'):
        if not positive(criteria.get(name)):
            missing.append('Positive scientific criterion missing: ' + name)
    for name in ('NVE_uncertainty_rule', 'RDF_metric_and_radial_range',
                 'uncertainty_and_stationarity_rules', 'sequential_analysis_coverage_policy'):
        if not isinstance(criteria.get(name), dict) or not criteria[name]:
            missing.append('Structured scientific rule missing: ' + name)
    pairs = criteria.get('RDF_pair_tolerances', {})
    if not isinstance(pairs, dict) or not all(positive(pairs.get(pair)) for pair in ('OO', 'OH', 'HH')):
        missing.append('Positive OO/OH/HH RDF tolerances missing')
    if not isinstance(protocol.get('sampling_plan'), dict) or not protocol['sampling_plan']:
        missing.append('Approved finite sampling plan missing')
    return missing


def load_preparation_protocol(path):
    path = Path(path)
    p = yaml.safe_load(path.read_text())
    if p.get('phase') != 'P7' or p.get('mode') not in ('engineering_preparation', 'application_confirmation'):
        raise ValueError('Unsupported P7 protocol/mode')
    domain = p['application']
    if (domain['elements'] != ['H', 'O'] or domain['pbc'] != [True] * 3
            or domain['charge_e'] != 0 or domain['property_atoms'] != [192]):
        raise ValueError('Only the proposed neutral periodic 192-atom water scope is implemented')
    if not positive(domain['temperature_K']) or not positive(domain['imposed_density_kg_m3']):
        raise ValueError('Finite positive application state required')
    execution = p['execution']
    if execution['maximum_heavy_jobs_per_physical_GPU'] != 1 or execution['session_independent_services'] is not True:
        raise ValueError('Per-device exclusivity and persistent jobs are mandatory')
    selection = p['selection']
    if (selection['use_confirmation_labels_for_selection'] is not False
            or selection['require_sealed_single_checkpoint'] is not True
            or selection['on_confirmation_failure'] != 'NO_QUALIFIED_MODEL'):
        raise ValueError('Confirmation data firewall cannot be disabled')
    if p['mode'] == 'application_confirmation':
        # A scientific executor must additionally verify approval/reference
        # manifests and sealed access. This preparation loader never authorizes it.
        raise ValueError('Use a verified confirmation executor; preparation mode cannot authorize confirmation')
    return p


def verify_approval_binding(protocol_path, approval_path):
    p = yaml.safe_load(Path(protocol_path).read_text())
    approval = json.loads(Path(approval_path).read_text())
    missing = confirmation_blockers(p, approval)
    if approval.get('approved_protocol_content_sha256') != sha256(protocol_path):
        missing.append('Approved protocol hash differs from actual file')
    if missing:
        raise ValueError('; '.join(missing))
    return approval
