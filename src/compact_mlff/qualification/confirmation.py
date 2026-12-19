"""Single-model, one-attempt confirmation access.

These guards are infrastructure, not a certificate of reference quality. A real
reference audit and scientific approval must supply the evidence they bind.
"""
import json
from pathlib import Path
import yaml

from compact_mlff.data.split import sha256
from compact_mlff.project import project_root
from compact_mlff.qualification.protocol import positive, verify_approval_binding
from compact_mlff.resources import utc
from compact_mlff.workflow.runner import load_artifact


CANONICAL_MANIFEST_SHA256 = '1252a92114c41f40564fd5f3f881a60699987ddbc8bb5abb7dff0e10a56f16da'


def canonical_exclusions():
    path = project_root() / 'data/normalized/water_v1/dataset_manifest.json'
    if sha256(path) != CANONICAL_MANIFEST_SHA256:
        raise ValueError('Canonical data-role manifest changed')
    manifest = json.loads(path.read_text())
    ids = {item for role in ('train', 'valid', 'test') for item in manifest['splits'][role]}
    digests = {row['sha256'] for entries in manifest['files'].values() for row in entries.values()}
    return ids, digests


def exclusive_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        __import__('os').fsync(handle.fileno())
    return record


def check_reference_role(reference, prior_ids):
    """Validate a new quarantined role without opening its coordinates/labels."""
    if reference.get('role') != 'independent_confirmation' or reference.get('status') != 'AUDITED_APPROVED':
        raise ValueError('A separately audited independent confirmation role is required')
    ids = reference.get('configuration_ids')
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
        raise ValueError('Explicit nonempty confirmation IDs required')
    if len(ids) != len(set(ids)) or set(ids) & set(prior_ids):
        raise ValueError('Confirmation roles overlap prior data or contain duplicates')
    for key in ('source', 'source_revision', 'reference_method', 'units', 'group_independence_evidence',
                'near_duplicate_audit', 'state_compatibility_evidence', 'gauge_compatibility_evidence',
                'access_terms', 'data_sha256'):
        if not reference.get(key):
            raise ValueError('Unverified reference requirement: ' + key)
    digest = reference['data_sha256']
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Actual SHA256 required for confirmation data')
    for name in ('group_independence_evidence', 'near_duplicate_audit',
                 'state_compatibility_evidence', 'gauge_compatibility_evidence'):
        proof = reference[name]
        if not isinstance(proof, dict) or proof.get('status') != 'PASS':
            raise ValueError('Reference audit not passed: ' + name)
        if sha256(proof['path']) != proof.get('sha256'):
            raise ValueError('Reference audit receipt changed: ' + name)
    if reference.get('units') != {'energy': 'eV', 'force': 'eV/angstrom', 'length': 'angstrom'}:
        raise ValueError('Reference units require an explicit audited canonical conversion')
    return reference


def choose_development_candidate(rows):
    """Rank eligible checkpoints with comparable measured costs."""
    eligible = [row for row in rows if row['eligibility'] == 'PASS']
    if not eligible:
        rejected = all(row['eligibility'] == 'FAIL' for row in rows)
        return ('NO_QUALIFIED_MODEL' if rejected else 'UNDETERMINED'), None
    if any(not positive(row['median_seconds_per_ps']) for row in eligible):
        return 'UNDETERMINED_COST', None
    fastest = min(row['median_seconds_per_ps'] for row in eligible)
    winners = [row for row in eligible if row['median_seconds_per_ps'] == fastest]
    if len(winners) != 1:
        return 'UNDETERMINED_COST_TIE', None
    return 'PROVISIONAL_MODEL', winners[0]


def seal_provisional(protocol_path, approval_path, development_decision_path):
    """Seal exactly one development-selected checkpoint before label access."""
    verify_approval_binding(protocol_path, approval_path)
    protocol_path = Path(protocol_path).resolve()
    protocol = yaml.safe_load(protocol_path.read_text())
    if protocol.get('mode') != 'application_confirmation':
        raise ValueError('Scientific sealing requires approved application_confirmation mode')
    if protocol.get('confirmation_seal_source_sha256') != sha256(__file__):
        raise ValueError('Seal implementation differs from the approved protocol')
    references = protocol['references']
    reference_path = protocol_path.parent / references['independent_EF_manifest']
    if sha256(reference_path) != references.get('independent_EF_manifest_sha256'):
        raise ValueError('E/F reference content is not bound to approved protocol')
    structural_path = protocol_path.parent / references['structural_reference_manifest']
    if sha256(structural_path) != references.get('structural_reference_manifest_sha256'):
        raise ValueError('Structural reference content is not bound to approved protocol')
    structural = json.loads(structural_path.read_text())
    if structural.get('status') != 'AUDITED_APPROVED':
        raise ValueError('Structural reference is not audited/approved')
    prior_ids, prior_digests = canonical_exclusions()
    reference = check_reference_role(json.loads(reference_path.read_text()), prior_ids)
    if reference['data_sha256'] in prior_digests:
        raise ValueError('A prior dataset cannot serve as P7 confirmation')
    access = project_root() / 'runs/p7/confirmation_access' / (reference['data_sha256'] + '.json')
    if access.exists():
        raise ValueError('The independent E/F dataset already has a confirmation attempt')

    protocol_hash = sha256(protocol_path)
    decision = json.loads(Path(development_decision_path).read_text())
    policy = protocol['development_selection']
    if (decision.get('status') != 'PROVISIONAL_MODEL' or decision.get('used_confirmation_labels') is not False
            or decision.get('role') != 'development_only' or decision.get('protocol_sha256') != protocol_hash
            or decision.get('selector_sha256') != policy['selector_sha256']):
        raise ValueError('A provisional selection from this approved development protocol is required')
    index = protocol_path.parent / policy['candidate_inventory']
    if sha256(index) != policy['candidate_inventory_sha256']:
        raise ValueError('Approved candidate inventory changed')
    versions = json.loads(index.read_text())['versions']
    selected_id = decision.get('selected_version_id')
    matches = [row for row in versions if row['version_id'] == selected_id]
    if len(matches) != 1 or matches[0]['model_sha256'] != decision.get('selected_model_sha256'):
        raise ValueError('Development choice differs from the approved inventory')
    selected = matches[0]
    rows = decision['candidate_decisions']
    if (len(rows) != len(versions) or
            {(row['version_id'], row['model_sha256']) for row in rows}
            != {(row['version_id'], row['model_sha256']) for row in versions}):
        raise ValueError('Development receipt does not cover the approved inventory')
    outcome, winner = choose_development_candidate(rows)
    if (outcome != 'PROVISIONAL_MODEL' or winner['version_id'] != selected_id
            or winner['model_sha256'] != selected['model_sha256']):
        raise ValueError('Development receipt lacks one uniquely lowest-cost eligible version')
    artifact_path = Path(selected['artifact']).resolve()
    if sha256(artifact_path) != selected['artifact_sha256']:
        raise ValueError('Selected checkpoint artifact changed')
    artifact = load_artifact(artifact_path)
    from .qe_target import verify_target
    verify_target(protocol, artifact, reference, structural)
    weight_hash = sha256(artifact.model_path)
    if weight_hash != selected['model_sha256']:
        raise ValueError('Selected checkpoint weights changed')
    record = dict(sealed_utc=utc(), model_sha256=weight_hash, version_id=selected_id,
                  artifact=str(artifact_path), artifact_sha256=selected['artifact_sha256'],
                  protocol=str(Path(protocol_path).resolve()), protocol_sha256=protocol_hash,
                  approval=str(Path(approval_path).resolve()), approval_sha256=sha256(approval_path),
                  reference_manifest=str(Path(reference_path).resolve()), reference_sha256=sha256(reference_path),
                  structural_reference=str(structural_path.resolve()), structural_reference_sha256=sha256(structural_path),
                  confirmation_data_sha256=reference['data_sha256'],
                  development_decision=str(Path(development_decision_path).resolve()),
                  development_decision_sha256=sha256(development_decision_path),
                  on_failure='NO_QUALIFIED_MODEL', source_sha256=sha256(__file__))
    path = project_root() / 'runs/p7/confirmation_seals' / (protocol_hash + '.json')
    exclusive_json(path, record)
    return path


def verify_seal(seal_path):
    """Verify the canonical seal and content binding without reading labels."""
    seal = json.loads(Path(seal_path).read_text())
    for name in ('artifact', 'protocol', 'approval', 'reference_manifest', 'structural_reference', 'development_decision'):
        key = 'reference_sha256' if name == 'reference_manifest' else name + '_sha256'
        if sha256(seal[name]) != seal[key]:
            raise ValueError('Sealed input changed: ' + name)
    if sha256(__file__) != seal['source_sha256']:
        raise ValueError('Confirmation access implementation changed after sealing')
    artifact = load_artifact(seal['artifact'])
    if sha256(artifact.model_path) != seal['model_sha256']:
        raise ValueError('Sealed model weights changed')
    verify_approval_binding(seal['protocol'], seal['approval'])
    canonical = project_root() / 'runs/p7/confirmation_seals' / (seal['protocol_sha256'] + '.json')
    if Path(seal_path).read_bytes() != canonical.read_bytes():
        raise ValueError('Input differs from the registered confirmation seal')
    reference = json.loads(Path(seal['reference_manifest']).read_text())
    if seal['confirmation_data_sha256'] != reference['data_sha256']:
        raise ValueError('Sealed confirmation dataset digest differs from its manifest')
    protocol = yaml.safe_load(Path(seal['protocol']).read_text())
    if protocol['references'].get('target_basis') == 'QE_7.6_PBE_PAW_PES':
        from .qe_target import verify_target
        verify_target(protocol, artifact, reference, json.loads(Path(seal['structural_reference']).read_text()))
    return seal


def claim_confirmation_access(seal_path):
    """Consume the dataset's sole evaluation attempt before any label reading.

    The ledger is keyed by data content. Runtime failures consume an attempt.
    """
    seal = verify_seal(seal_path)
    record = dict(status='ACCESS_CLAIMED', claimed_utc=utc(), seal=str(Path(seal_path).resolve()),
                  seal_sha256=sha256(seal_path), selected_model_sha256=seal['model_sha256'],
                  data_sha256=seal['confirmation_data_sha256'],
                  policy='One attempt consumed before parsing; no fallback or automatic retry')
    ledger = project_root() / 'runs/p7/confirmation_access' / (seal['confirmation_data_sha256'] + '.json')
    exclusive_json(ledger, record)
    return record
