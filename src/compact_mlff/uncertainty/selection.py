"""Development-only, calculator-free proposal and uncertainty-aware batch selection."""

from collections import Counter, defaultdict

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from compact_mlff.physics.cache import structure_hash
from compact_mlff.study.chemistry import domain, geometry_key, vocabulary
from compact_mlff.study.design import acquire, descriptor
from compact_mlff.study.inputs import Frame

STRATEGIES = (
    "random",
    "diversity",
    "adaptive",
    "committee",
    "risk",
    "risk_diversity",
    "intervention",
)


def _check_pool(frames):
    if any(f.role != "pool" for f in frames):
        raise ValueError("Use only development pool frames for acquisition and generation")
    if len({f.id for f in frames}) != len(frames):
        raise ValueError("Duplicate pool ID")


def _signals(prediction):
    risk = float(prediction["risk"])
    spread = float(prediction["spread"])
    novelty = float(prediction["novelty"])
    committee = float(prediction.get("committee", spread))
    if not (
        0 <= risk <= 1
        and np.isfinite([spread, novelty, committee]).all()
        and min(spread, novelty, committee) >= 0
    ):
        raise ValueError("Invalid uncertainty signals")
    return dict(
        risk=risk,
        spread=spread,
        committee=committee,
        novelty=novelty,
        calibrated=bool(prediction["calibrated"]),
    )


def _adaptive(training, candidates, prices, context):
    """Collect the original study acquisition metrics for every candidate."""
    if not context:
        raise ValueError("Adaptive replay needs independent development feedback")
    metrics = {}

    def record(identifier, row):
        metrics[identifier] = dict(row)
        return row["score"]

    costs = {f.system: prices[f.id] for f in candidates}
    acquire(
        training,
        candidates,
        context["validation"],
        context["errors"],
        costs,
        context["weights"],
        1,
        context["radius"],
        prices=prices,
        scorer=record,
    )
    return metrics


def select(
    training,
    candidates,
    predictions,
    costs,
    *,
    strategy,
    batch,
    budget,
    seed,
    audit_slots=0,
    scorer=None,
    adaptive_context=None,
):
    """Select without accessing labels. Audit draws are uniform over affordable candidates.

    The intervention arm uses risk times marginal information per cost, with parent
    balancing. The risk_diversity ablation omits parent balancing. The controller
    decides whether to act on the intervention recommendation after comparisons.
    """
    _check_pool([*training, *candidates])
    if strategy not in STRATEGIES or not training:
        raise ValueError("Unknown strategy or empty training set")
    if not (
        type(batch) is int
        and type(audit_slots) is int
        and 0 <= audit_slots <= batch
        and budget >= 0
    ):
        raise ValueError("Invalid batch or budget")
    pool = sorted(candidates, key=lambda f: f.id)
    prices = {f.id: float(costs[f.id]) for f in pool}
    if any(not np.isfinite(c) or c <= 0 for c in prices.values()):
        raise ValueError("Expected positive finite costs")
    signals = {f.id: _signals(predictions[f.id]) for f in pool}
    chosen, records = [], []
    counts = Counter()
    rng = np.random.default_rng(seed)
    info = np.eye(training[0].x.shape[1]) + sum(f.x.T @ f.x / len(f.x) for f in training)
    for step in range(min(batch, len(pool))):
        audit = step < audit_slots
        affordable = [f for f in pool if prices[f.id] <= budget + 1e-10]
        lowest = min((counts[f.parent] for f in affordable), default=0)
        known = [*training, *chosen]
        tree = cKDTree(np.vstack([f.x for f in known]))
        baseline = (
            _adaptive(known, pool, prices, adaptive_context)
            if strategy == "adaptive" and not audit
            else {}
        )
        base = np.linalg.slogdet(info)[1]
        ranked = []
        for f in pool:
            cost = prices[f.id]
            signal = signals[f.id]
            gain = max(0.0, float(np.linalg.slogdet(info + f.x.T @ f.x / len(f.x))[1] - base))
            distance = tree.query(f.x)[0]
            # Only the adaptive baseline needs the exact original validation-gap metric.
            radius = (adaptive_context or {}).get("radius", 0.15)
            row = dict(
                id=f.id,
                system=f.system,
                parent=f.parent,
                step=step,
                audit=audit,
                selected=False,
                cost=cost,
                logdet_gain=gain,
                novel_fraction=float(np.mean(distance > radius)),
                **signal,
            )
            if audit or strategy == "random":
                score = rng.random()
            elif strategy == "adaptive":
                row.update(baseline[f.id])
                score = row["score"]
            elif strategy == "diversity":
                score = distance.mean()
            elif strategy == "committee":
                score = signal["committee"]
            elif strategy == "risk":
                score = signal["risk"]
            else:
                score = signal["risk"] * gain / cost
            row["default_score"] = row["score"] = float(score)
            if cost > budget + 1e-10:
                row["reason"] = "budget"
            elif strategy == "intervention" and not audit and counts[f.parent] > lowest:
                row["reason"] = "parent_balance"
            else:
                if scorer and not audit:
                    row["score"] = float(scorer(f.id, dict(row)))
                if not np.isfinite(row["score"]):
                    raise ValueError("Invalid acquisition score")
                ranked.append((row, f))
            records.append(row)
        if not ranked:
            break
        winner, item = min(ranked, key=lambda pair: (-pair[0]["score"], pair[1].id))
        winner["selected"] = True
        pool.remove(item)
        chosen.append(item)
        counts[item.parent] += 1
        info += item.x.T @ item.x / len(item.x)
        budget -= prices[item.id]
    return chosen, records


def _water_groups(a):
    """Map hydrogens to their nearest oxygen, independent of file order and PBC wrapping."""
    if a.get_chemical_formula(mode="hill", empirical=True) != "H2O":
        return None
    oxygens = np.flatnonzero(a.numbers == 8)
    if len(oxygens) < 2:
        return None
    hydrogens = np.flatnonzero(a.numbers == 1)
    distances = a.get_all_distances(mic=True)[np.ix_(hydrogens, oxygens)]
    assigned = distances.argmin(axis=1)
    groups = [[int(o), *hydrogens[assigned == i].tolist()] for i, o in enumerate(oxygens)]
    if any(len(g) != 3 for g in groups) or not np.all(
        (distances.min(axis=1) > 0.65) & (distances.min(axis=1) < 1.25)
    ):
        raise ValueError("Expected intact water molecules for targeted generation")
    return groups


def _perturb(original, hotspot, groups, rotation, rng):
    # Construct fresh Atoms to discard stale label arrays, calculators and metadata.
    a = Atoms(
        numbers=original.numbers, positions=original.positions, cell=original.cell, pbc=original.pbc
    )
    sign = rng.choice([-1.0, 1.0])
    if groups:
        center, *hydrogens = next(g for g in groups if hotspot in g)
        neighbors = [g[0] for g in groups if g[0] != center]
        vec = a.get_distances(center, neighbors, mic=True, vector=True)
        axis = vec[np.argmin(np.linalg.norm(vec, axis=1))]
        axis /= np.linalg.norm(axis)
        if rotation:
            bonds = a.get_distances(center, hydrogens, mic=True, vector=True)
            bond = bonds[hydrogens.index(hotspot)] if hotspot != center else bonds[0]
            normal = np.cross(axis, bond)
            if np.linalg.norm(normal) < 1e-8:
                normal = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
            angle = sign * rng.uniform(0.05, 0.45)
            rot = Rotation.from_rotvec(angle * normal / np.linalg.norm(normal))
            a.positions[hydrogens] += rot.apply(bonds) - bonds
            return a, "water_rotate"
        a.positions[[center, *hydrogens]] += axis * sign * rng.uniform(0.04, 0.30)
        return a, "water_separation"
    if a.pbc.all() and rotation:
        a.set_cell(a.cell.array * (1 + sign * rng.uniform(0.003, 0.025)), scale_atoms=True)
        return a, "strain"
    direction = rng.normal(size=3)
    a.positions[hotspot] += direction / np.linalg.norm(direction) * rng.uniform(0.015, 0.09)
    return a, "displace"


def _safe(a, original, groups):
    if a.pbc.all():
        heights = 1 / np.linalg.norm(np.linalg.inv(a.cell.array), axis=0)
        if heights.min() < 2 * np.max(covalent_radii[a.numbers]):
            return False
    i, j = np.triu_indices(len(a), 1)
    distances = a.get_all_distances(mic=True)[i, j]
    if groups:
        membership = np.empty(len(a), int)
        for k, g in enumerate(groups):
            membership[g] = k
        count = (a.numbers[i] == 8).astype(int) + (a.numbers[j] == 8)
        contact = np.take([1.1, 1.4, 2.3], count)
        return not np.any((membership[i] != membership[j]) & (distances < contact))
    old = original.get_all_distances(mic=True)[i, j]
    radii = covalent_radii[a.numbers]
    return not np.any(distances < np.maximum(0.8 * old, 0.72 * (radii[i] + radii[j])))


def generate(training, excluded, cfg, predictor, *, seed, attempts, keep):
    """Target high-risk pool atoms. Excluded geometries are only duplicate screens."""
    _check_pool(training)
    if not training or not (0 < keep <= attempts):
        raise ValueError("Expected seed structures and 0 < keep <= attempts")
    known = defaultdict(list)
    for frame in [*training, *excluded]:
        if frame.role not in ("pool", "valid", "probe", "calibration"):
            raise ValueError("Expected development structures only")
        if len(frame.atoms) > 2048:
            raise ValueError("Targeted screening supports at most 2048 atoms per frame")
        known[tuple(sorted(frame.atoms.numbers))].append(geometry_key(frame.atoms))
    species = vocabulary(training)
    rng = np.random.default_rng(seed)
    parents = []
    weights = []
    for frame in training:
        domain(frame.atoms)
        prediction = predictor.predict(frame)
        risks = np.array([item["risk"] for item in prediction["atoms"]], float)
        if len(risks) != len(frame.atoms) or not np.isfinite(risks).all():
            raise ValueError("Missing or invalid local risks")
        parents.append((frame, int(risks.argmax()), _water_groups(frame.atoms)))
        weights.append(max(0.0, float(risks.max())) + 0.01)
    weights = np.asarray(weights) / sum(weights)
    candidates = []
    rejected = Counter()
    for i in range(attempts):
        parent, hotspot, groups = parents[rng.choice(len(parents), p=weights)]
        a, op = _perturb(parent.atoms, hotspot, groups, i % 2, rng)
        if not _safe(a, parent.atoms, groups):
            rejected["contacts"] += 1
            continue
        try:
            key = geometry_key(a)
            x = descriptor(a, species, cfg["cutoff"])
        except ValueError:
            rejected["geometry"] += 1
            continue
        bucket = known[tuple(sorted(a.numbers))]
        if any(np.max(abs(key - other)) <= 1e-5 for other in bucket):
            rejected["duplicate"] += 1
            continue
        bucket.append(key)
        name = f"{parent.system}-uq-{seed}-{i}"
        a.info.update(group_id=parent.parent, role="pool", proposal_id=name, operation=op)
        candidate = Frame(name, parent.system, "pool", parent.parent, a, x, structure_hash(a))
        pred = predictor.predict(candidate)
        row = dict(
            id=name,
            system=parent.system,
            parent=parent.id,
            group_id=parent.parent,
            hotspot=hotspot,
            element=a[hotspot].symbol,
            operation=op,
            **_signals(pred),
        )
        candidates.append((candidate, row, pred))
    # Recompute information gain after each pick and balance sources.
    method = cfg.get("methods", {}).get(cfg.get("target"), {})
    costs = {
        f.id: method.get("cost", 1.0) * len(f.atoms) ** method.get("size_exponent", 1.0)
        for f, _, _ in candidates
    }
    shortlist, records = select(
        training,
        [f for f, _, _ in candidates],
        {f.id: p for f, _, p in candidates},
        costs,
        strategy="intervention",
        batch=keep,
        budget=np.inf,
        seed=seed,
    )
    rows = {f.id: row for f, row, _ in candidates}
    return shortlist, dict(
        seed=seed,
        attempted=attempts,
        label_calls=0,
        rejected=dict(rejected),
        admissible=len(candidates),
        selected=[rows[f.id] for f in shortlist],
        scores=records,
    )
