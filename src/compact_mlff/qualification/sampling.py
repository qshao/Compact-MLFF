"""Replica-level descriptive statistics with explicit independence limitations.

Frames estimate each trajectory's mean. Independent trajectories, when actually
verified, form the outer statistical units. These diagnostics never certify
equilibration, adequate sampling, reference agreement or scientific acceptance.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from compact_mlff.data.split import sha256
from compact_mlff.evaluation.property_water import effective_sample_size, nullable


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _series(row):
    for key in ('replica_id', 'trajectory_root'):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError('Explicit replica/root identity required')
    for key in ('initial_state_sha256', 'trajectory_sha256', 'model_sha256', 'protocol_sha256', 'observable_sha256', 'state_sha256'):
        if not _digest(row.get(key)):
            raise ValueError('Explicit identity SHA256 required: ' + key)
    for key in ('production_steps', 'sampling_stride_steps'):
        if type(row.get(key)) is not int or row[key] <= 0:
            raise ValueError('Positive explicit workload required: ' + key)
    eq = row.get('equilibration_steps')
    if type(eq) is not int or eq < 0:
        raise ValueError('Explicit nonnegative equilibration boundary required')
    timestep = row.get('timestep_fs')
    if type(timestep) not in (int, float) or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('Finite positive timestep required')
    stride = row['sampling_stride_steps']
    if row['production_steps'] % stride:
        raise ValueError('Production length must contain complete sampling intervals')
    steps = np.asarray(row['steps'])
    values = np.asarray(row['values'], dtype=float)
    expected = np.arange(eq + stride, eq + row['production_steps'] + 1, stride)
    if (steps.ndim != 1 or steps.dtype.kind not in 'iu' or not np.array_equal(steps, expected)
            or values.ndim != 2 or values.shape[0] != len(expected) or len(values) < 4
            or not values.shape[1] or not np.isfinite(values).all()):
        raise ValueError('Finite complete production series on the exact post-equilibration grid required')
    return values


def _independence(row):
    evidence = row.get('independence_evidence')
    if evidence is None:
        return False
    if not isinstance(evidence, dict) or sha256(evidence['path']) != evidence.get('sha256'):
        raise ValueError('Independence receipt missing or changed')
    receipt = json.loads(Path(evidence['path']).read_text())
    if (receipt.get('status') != 'VERIFIED_FOR_STATED_SCOPE'
            or receipt.get('trajectory_root') != row['trajectory_root']
            or receipt.get('initial_state_sha256') != row['initial_state_sha256']
            or not receipt.get('method') or not receipt.get('reviewer')):
        raise ValueError('Independence receipt does not verify this trajectory/start')
    return True


def replica_summary(traces, *, block_sizes, confidence):
    """Equally weight replica means, never atoms, bins, frames or training seeds.

    The optional interval is a Student-t interval over verified independent
    replica means. Its coverage is conditional on independence and the usual
    distributional assumptions; it is not valid for arbitrary repeated looks.
    Unknown independence suppresses that interval. Within-replica block errors,
    ESS and half differences are diagnostics, not a convergence decision.
    """
    if not traces:
        raise ValueError('At least one actual production series required')
    if type(confidence) not in (int, float) or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('Explicit confidence between zero and one required')
    if (not isinstance(block_sizes, list) or not block_sizes
            or any(type(size) is not int or size < 1 for size in block_sizes)
            or len(set(block_sizes)) != len(block_sizes)):
        raise ValueError('Distinct explicit positive block sizes required')
    for key in ('replica_id', 'trajectory_root', 'initial_state_sha256', 'trajectory_sha256'):
        entries = [row.get(key) for row in traces]
        if len(set(entries)) != len(entries):
            raise ValueError('Duplicate replica/root/initial state cannot establish independence: ' + key)
    for key in ('model_sha256', 'protocol_sha256', 'observable_sha256', 'state_sha256', 'timestep_fs'):
        if any(row.get(key) != traces[0].get(key) for row in traces):
            raise ValueError('Replicas have incompatible ' + key)
    per_replica = []
    means = []
    verified = []
    saved = set()
    repeated_observables = []
    width = None
    for row in traces:
        values = _series(row)
        if width is not None and values.shape[1] != width:
            raise ValueError('Replicas have incompatible observable dimensions')
        width = values.shape[1]
        # Equal observables alone do not establish duplicate trajectories.
        # Constant coordinates/counts may agree in independent simulations.
        digest = hashlib.sha256(str(values.shape).encode() + values.tobytes()).hexdigest()
        if digest in saved:
            repeated_observables.append(row['replica_id'])
        saved.add(digest)
        verified.append(_independence(row))
        mean = values.mean(axis=0)
        means.append(mean)
        ess, tau = effective_sample_size(values)
        half = len(values) // 2
        blocks = []
        for size in block_sizes:
            count = len(values) // size
            used = count * size
            block = dict(block_frames=size, blocks=count, frames_used=used,
                         discarded_tail_frames=len(values) - used)
            if count < 2:
                block.update(status='INSUFFICIENT_BLOCKS', standard_error=None,
                             conditional_halfwidth=None)
            else:
                block_means = values[:used].reshape(count, size, width).mean(axis=1)
                error = block_means.std(axis=0, ddof=1) / np.sqrt(count)
                # Degenerate block variation cannot demonstrate precision.
                interval = student_t.ppf((1 + confidence) / 2, count - 1) * error
                interval[error == 0] = np.nan
                block.update(status='DESCRIPTIVE_ONLY', block_means=block_means.tolist(),
                             standard_error=nullable(error), conditional_halfwidth=nullable(interval))
            blocks.append(block)
        per_replica.append(dict(replica_id=row['replica_id'], trajectory_root=row['trajectory_root'],
                                initial_state_sha256=row['initial_state_sha256'], frames=len(values),
                                production_duration_ps=row['production_steps'] * row['timestep_fs'] / 1000,
                                mean=mean.tolist(), effective_samples=nullable(ess),
                                integrated_autocorrelation_frames=nullable(tau),
                                absolute_half_mean_difference=np.abs(values[:half].mean(axis=0) - values[half:].mean(axis=0)).tolist(),
                                blocks=blocks, independence_receipt=row.get('independence_evidence')))
    means = np.stack(means)
    center = means.mean(axis=0)
    interval = None
    error = None
    if len(means) >= 2:
        se = means.std(axis=0, ddof=1) / np.sqrt(len(means))
        error = nullable(se)
        if all(verified):
            halfwidth = student_t.ppf((1 + confidence) / 2, len(means) - 1) * se
            halfwidth[se == 0] = np.nan
            interval = dict(confidence=confidence, degrees_of_freedom=len(means) - 1,
                            lower=nullable(center - halfwidth), upper=nullable(center + halfwidth),
                            scope='Conditional approximate Student-t interval over independent replica means; fixed-endpoint use only')
    return dict(status='EXPLORATORY_PROPERTY_ONLY', application_validated=False,
                convergence='NOT_CERTIFIED', independence='VERIFIED_BY_RECEIPTS' if all(verified) else 'UNVERIFIED',
                replicas=len(traces), total_saved_frames=sum(r['frames'] for r in per_replica),
                mean=center.tolist(), replica_means=means.tolist(), replica_standard_error=error,
                identical_observable_series_replica_ids=repeated_observables,
                replica_interval=interval, per_replica=per_replica,
                weighting='Equal weight per replica; frames/atoms/bins and distinct trained models are never outer independent samples',
                limitations=['Stationarity, block independence and adequate ESS have not been certified.',
                             'Receipt identity is checked; the scientific evidence behind each receipt still requires audit.',
                             'Finite-replica Student-t coverage is not exact when replica means have unequal variances or nonnormal distributions.',
                             'Descriptive intervals do not supply valid optional-stopping or simultaneous-bin coverage.',
                             'No approved tolerance or independent-reference comparison is inferred.'])
