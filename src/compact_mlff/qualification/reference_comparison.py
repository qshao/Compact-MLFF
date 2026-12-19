"""Exact-definition RDF comparison, without silent state/grid transformations."""
import numpy as np
from scipy.stats import t as student_t


DEFINITION_KEYS = ('temperature_K', 'imposed_density_kg_m3', 'ensemble',
                   'elements', 'pbc', 'nuclear_treatment', 'pair_convention',
                   'normalization', 'finite_size_basis', 'target_basis')


def compatibility_issues(model_definition, reference_definition):
    """Unknown or different definitions require an audited protocol revision.

    Deliberate experiment/PES/finite-size relationships belong in a prospective
    approved compatibility/transform record, not an undocumented tolerance here.
    """
    issues = []
    for key in DEFINITION_KEYS:
        left, right = model_definition.get(key), reference_definition.get(key)
        if left is None or right is None or left == 'UNKNOWN' or right == 'UNKNOWN':
            issues.append('Unverified definition: ' + key)
        elif left != right:
            issues.append('Mismatched definition: ' + key)
    return issues


def compare_rdf(model_definition, reference_definition, model_grid, reference_grid,
                model_curves, reference_curves, *, pairs, radial_range_A, weights):
    """Weighted mean absolute curve deviation on an exact shared radial grid.

    This is an explicitly named diagnostic metric, not a default approved P7
    criterion. A reference-state/normalization mismatch is rejected before any
    array comparison. No interpolation, smoothing, rescaling or temperature
    adjustment is performed. Correlated-bin uncertainty is not fabricated from
    pointwise error bars; adequate replica/reference treatment remains required.
    """
    issues = compatibility_issues(model_definition, reference_definition)
    if issues:
        raise ValueError('; '.join(issues))
    if not isinstance(pairs, list) or not pairs or len(set(pairs)) != len(pairs) or any(pair not in ('OO', 'OH', 'HH') for pair in pairs):
        raise ValueError('Explicit distinct supported pairs required')
    grid = np.asarray(model_grid, dtype=float)
    other = np.asarray(reference_grid, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0) or not np.array_equal(grid, other)):
        raise ValueError('Exact same finite increasing radial grid required; no implicit interpolation')
    bounds = np.asarray(radial_range_A, dtype=float)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
            or not all(np.any(grid == value) for value in bounds)):
        raise ValueError('Explicit interval endpoints must lie on the exact shared grid')
    selected = (grid >= bounds[0]) & (grid <= bounds[1])
    weight = np.asarray(weights, dtype=float)
    if weight.shape != grid.shape or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError('Finite nonnegative weights on the full radial grid required')
    r, w = grid[selected], weight[selected]
    denominator = np.trapz(w, r)
    if denominator <= 0:
        raise ValueError('Positive integrated comparison weight required')
    results = {}
    for pair in pairs:
        a = np.asarray(model_curves[pair], dtype=float)
        b = np.asarray(reference_curves[pair], dtype=float)
        if a.shape != grid.shape or b.shape != grid.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Finite pair curves on the exact radial grid required')
        delta = a[selected] - b[selected]
        results[pair] = dict(weighted_mean_absolute_deviation=float(np.trapz(np.abs(delta) * w, r) / denominator),
                             signed_difference=delta.tolist(), compared_bins=len(r))
    return dict(status='REFERENCE_COMPARISON_DIAGNOSTIC_ONLY', application_validated=False,
                metric='Integral w(r)*abs(g_model-g_ref) dr / integral w(r) dr; trapezoidal grid integration',
                radial_range_A=bounds.tolist(), r_A=r.tolist(), pairs=results,
                transformations_applied=False, uncertainty='NOT_QUANTIFIED',
                limitations='No acceptance threshold applied. Correlated model/reference uncertainty, provenance approval and adequate sampling are separate mandatory gates.')


def compare_shell_replicas(model_definition, reference_definition, model_edges, reference_edges,
                           replica_means, reference, *, radial_range_A, shell_weights,
                           independent_replicas, model_family_alpha, reference_family_alpha):
    """Bound the departure of an equal-replica mean RDF from a reference RDF.

    Arrays use OO, OH, HH rows on one shell grid. Weights are integrated shell
    masses chosen prospectively, including zero masses for excluded observables.
    The interval uses approximate Bonferroni Student-t model bands at a fixed
    endpoint and a separately audited simultaneous reference envelope. The
    reference can also be a declared fixed curve defining the target.
    """
    issues = compatibility_issues(model_definition, reference_definition)
    if issues:
        raise ValueError('; '.join(issues))
    edges = np.asarray(model_edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or edges[0] < 0
            or not np.all(np.diff(edges) > 0) or not np.array_equal(edges, reference_edges)):
        raise ValueError('One exact, finite, increasing shared shell grid is required')
    bounds = np.asarray(radial_range_A, dtype=float)
    if (bounds.shape != (2,) or not bounds[0] < bounds[1]
            or not all(np.any(edges == x) for x in bounds)):
        raise ValueError('Radial interval must span one or more complete shells')
    in_range = (edges[:-1] >= bounds[0]) & (edges[1:] <= bounds[1])
    shape = (3, len(edges) - 1)
    weights = np.asarray(shell_weights, dtype=float)
    if (weights.shape != shape or not np.isfinite(weights).all() or np.any(weights < 0)
            or any(not np.any(row[in_range] > 0) for row in weights)):
        raise ValueError('Each pair needs finite nonnegative shell weights and positive mass in range')
    weights = np.where(in_range, weights, 0.)
    weights /= weights.max(axis=1, keepdims=True)
    weights /= weights.sum(axis=1, keepdims=True)
    included = weights > 0
    curves = np.asarray(replica_means, dtype=float)
    if (curves.ndim != 3 or curves.shape[1:] != shape or len(curves) == 0
            or not np.isfinite(curves).all() or np.any(curves < 0)):
        raise ValueError('Finite nonnegative replica means are required for every pair and shell')
    if type(independent_replicas) is not bool:
        raise ValueError('Replica independence must be explicitly verified or unverified')
    if (type(model_family_alpha) not in (int, float) or type(reference_family_alpha) not in (int, float)
            or not 0 < model_family_alpha < 1 or not 0 <= reference_family_alpha < 1
            or model_family_alpha + reference_family_alpha >= 1):
        raise ValueError('Explicit model and reference family error budgets are required')

    center, lower, upper = (np.asarray(reference[key], dtype=float) for key in ('point', 'lower', 'upper'))
    if (any(a.shape != shape or not np.isfinite(a).all() for a in (center, lower, upper))
            or np.any(lower < 0) or np.any(lower > center) or np.any(center > upper)):
        raise ValueError('A nonnegative reference estimate and ordered simultaneous bounds on the grid are required')
    if reference_family_alpha == 0 and not (np.array_equal(lower, center) and np.array_equal(upper, center)):
        raise ValueError('A fixed reference target requires identical point and envelope arrays')
    if reference_family_alpha > 0 and np.array_equal(lower, upper):
        raise ValueError('A reference uncertainty envelope must carry nonzero width')

    mean = curves.mean(axis=0)
    point = np.sum(weights * np.abs(mean - center), axis=1)
    pairs = {pair: dict(point=float(value), lower=None, upper=None, status='UNVERIFIED_MODEL_INDEPENDENCE')
             for pair, value in zip(('OO', 'OH', 'HH'), point, strict=True)}
    count = int(included.sum())
    critical = None
    if independent_replicas and len(curves) < 2:
        for result in pairs.values():
            result['status'] = 'INSUFFICIENT_REPLICAS'
    if independent_replicas and len(curves) >= 2:
        critical = float(student_t.isf(model_family_alpha / (2 * count), len(curves) - 1))
        if not np.isfinite(critical):
            raise ValueError('Model error budget gives an unusable critical value')
        error = curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
        nondegenerate = np.ptp(curves, axis=0) > 0
        model_lower = np.maximum(0, mean - critical * error)
        model_upper = mean + critical * error
        nearest = np.maximum(0, np.maximum(model_lower - upper, lower - model_upper))
        farthest = np.maximum(np.abs(model_lower - upper), np.abs(model_upper - lower))
        for i, result in enumerate(pairs.values()):
            undefined = included[i] & ~nondegenerate[i]
            if undefined.any():
                result.update(status='DEGENERATE_MODEL_VARIANCE',
                              shells_without_interval=np.flatnonzero(undefined).tolist())
                continue
            result.update(status='CONDITIONAL_INTERVAL', lower=float(weights[i] @ nearest[i]),
                          upper=float(weights[i] @ farthest[i]))
    return dict(status='RDF_METRICS_COMPUTED', pairs=pairs, radial_range_A=bounds.tolist(),
                replicas=len(curves), family_shell_count=count, model_t_critical=critical,
                model_family_alpha=model_family_alpha, reference_family_alpha=reference_family_alpha,
                joint_nominal_confidence=1 - model_family_alpha - reference_family_alpha,
                reference_treatment='fixed_target' if reference_family_alpha == 0 else 'simultaneous_envelope',
                metric='weighted mean absolute shell deviation of the equal-replica mean curve',
                interval_scope='Conditional approximate fixed-endpoint coverage across all weighted pairs and shells',
                application_validated=False)
