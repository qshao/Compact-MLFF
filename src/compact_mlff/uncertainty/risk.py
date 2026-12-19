"""Group-held-out force risk for the portable radial pair baseline.

Spread and force-vector magnitudes are in meV/Å. The observation step requires
an explicit label. Prediction never queries a frame's attached calculator.
"""

from collections import defaultdict
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from ..physics.base import content_hash
from ..physics.cache import payload_hash, structure_hash
from ..study.chemistry import vocabulary
from ..study.design import basis, neighbors

VERSION = "pair-group-risk-v1"
LIMITS = ("energy_meV_atom", "force_meV_A", "worst_meV_A")


def _reference(f, label):
    forces = np.asarray(label["forces"], float)
    energy = float(label["energy"])
    if (
        forces.shape != (len(f.atoms), 3)
        or not np.isfinite(forces).all()
        or not np.isfinite(energy)
    ):
        raise ValueError("Invalid development energy or forces")
    return energy, forces


def _folds(rows):
    """Disjoint blocks of parent groups, with a bounded number of fits."""
    groups = sorted({f.parent for f in rows})
    n = min(5, len(groups))
    for i in range(n):
        held = set(groups[i::n])
        yield [f for f in rows if f.parent not in held], [f for f in rows if f.parent in held]


def _committee(rows, matrices):
    """Same energy/force normalization and regularization as study.design.fit.

    Reuse basis matrices for every group holdout to avoid repeated neighbor lists.
    Column zero contains the deployed estimator, not an ensemble average.
    """

    def solve(frames):
        x, y = zip(*(matrices[f.id] for f in frames), strict=True)
        reg = np.eye(x[0].shape[1]) * 1e-4
        reg[0, 0] = 0
        return np.linalg.lstsq(
            np.vstack((*x, reg)), np.concatenate((*y, np.zeros(len(reg)))), rcond=None
        )[0]

    coef = np.column_stack([solve(rows), *(solve(subset) for subset, _ in _folds(rows) if subset)])
    return coef, cKDTree(np.vstack([f.x for f in rows]))


def _features(row, atom=False):
    return [
        np.log1p(row["spread"]),
        np.log1p(row["novelty"]),
        np.log1p(row["coordination"] if atom else len(row["atoms"])),
    ]


class _ResidualMap:
    """Local empirical risk with one nearest example per parent group."""

    def __init__(self, observed):
        grouped = defaultdict(list)
        for row in observed:
            grouped[row["group"]].append(row)
        self.groups = []
        for rows in grouped.values():
            atoms = [a for r in rows for a in r["atoms"]]
            self.groups.append(
                (
                    cKDTree([_features(r) for r in rows]),
                    np.asarray([r["failed"] for r in rows], float),
                    cKDTree([_features(a, True) for a in atoms]),
                    np.asarray([a["error_meV_A"] for a in atoms]),
                )
            )

    def predict(self, row):
        # Gaussian distance weights with Laplace smoothing avoid 0/1 estimates
        # from rare events. Bound the influence of long, correlated trajectories.
        frame = _features(row)
        atoms = [_features(a, True) for a in row["atoms"]]
        votes = []
        errors = []
        distances = []
        for tree, failure, atom_tree, residual in self.groups:
            d, i = tree.query(frame)
            votes.append((float(d), failure[i]))
            d, i = atom_tree.query(atoms)
            errors.append(residual[i])
            distances.append(d)
        d, y = np.asarray(votes).T
        w = np.exp(-0.5 * d * d)
        probability = float((1 + w @ y) / (2 + w.sum()))
        errors = np.array(errors)
        nearest = np.argsort(distances, axis=0, kind="stable")[: min(8, len(errors))]
        local = np.take_along_axis(errors, nearest, axis=0)
        return probability, np.quantile(local, 0.9, axis=0)


class RiskModel:
    """Fit a grouped jackknife and estimate failure risk from out-of-fold errors.

    With fewer than four training groups risk is a ranking heuristic. The
    optional conformal set must be independent of fitting and selection. The
    group bound assumes exchangeable groups and a fixed predictor.
    """

    def __init__(self, training, labels, cfg, *, width=8, calibration=(), calibration_labels=None):
        train = list(training)
        cal = list(calibration)
        groups = {f.parent for f in train}
        cal_groups = {f.parent for f in cal}
        if not train or any(f.role != "pool" for f in train):
            raise ValueError("Risk training requires development pool frames")
        if any(f.role not in ("pool", "calibration") for f in cal) or groups & cal_groups:
            raise ValueError("Use separate development calibration groups")
        frames = train + cal
        if any(not isinstance(f.parent, str) or not f.parent.strip() for f in frames):
            raise ValueError("Missing source group")
        if len({f.id for f in frames}) != len(frames) or len(
            {structure_hash(f.atoms) for f in frames}
        ) != len(frames):
            raise ValueError("Overlapping risk frame IDs or structures")
        if cal and calibration_labels is None:
            raise ValueError("Missing calibration labels")
        self.species = vocabulary(train)
        self.cutoff = cfg["cutoff"]
        self.radius = cfg["radius"]
        self.width = width
        self.limits = {k: cfg["accuracy"][k] for k in LIMITS}
        self._map = None
        self._bound = None
        self._groups = groups | cal_groups
        self._ids = {f.id for f in frames}
        matrices = {}
        binding = []
        for f in train:
            e, force = self._basis(f)
            energy, target = _reference(f, labels[f.id])
            n = len(f.atoms)
            matrices[f.id] = (
                np.vstack([e / n, force.reshape(-1, len(e)) / np.sqrt(3 * n)]),
                np.r_[energy / n, target.ravel() / np.sqrt(3 * n)],
            )
            binding.append([f.id, f.parent, structure_hash(f.atoms), payload_hash(energy, target)])
        self._fit = _committee(train, matrices)
        observed = []
        if len(groups) >= 4:
            for subset, held in _folds(train):
                fit = _committee(subset, matrices)
                for f in held:
                    row = self._raw(f, fit)
                    observed.append(self._errors(f, labels[f.id], row))
            self._map = _ResidualMap(observed)
        scores = {}
        for f in cal:
            row = self._errors(f, calibration_labels[f.id], self._raw(f, self._fit))
            scores[f.parent] = max(
                scores.get(f.parent, 0.0),
                max(a["error_meV_A"] / a["predicted_error_meV_A"] for a in row["atoms"]),
            )
        order = ceil(0.95 * (len(scores) + 1))
        if order <= len(scores):
            self._bound = float(sorted(scores.values())[order - 1])
        self.summary = dict(
            version=VERSION,
            width=width,
            training_groups=len(groups),
            training_sha256=content_hash(binding),
            committee_size=self._fit[0].shape[1] - 1,
            oof_frames=len(observed),
            calibrated=self._map is not None,
            calibration_groups=len(cal_groups),
            mapping="grouped_oof" if observed else "heuristic_only",
            conformal_level=0.95,
            conformal_factor=self._bound,
            conformal_unit="maximum atom error ratio per independent source group",
            conformal_status="conditional_on_exchangeable_groups"
            if self._bound is not None
            else "insufficient_groups",
        )
        self.summary["model_id"] = content_hash(
            dict(
                summary=self.summary,
                cutoff=self.cutoff,
                radius=self.radius,
                limits=self.limits,
                scores=scores,
            )
        )

    def _basis(self, f):
        if not set(f.atoms.numbers).issubset(self.species):
            raise ValueError("Element outside fitted vocabulary")
        return basis(f.atoms, self.species, self.cutoff, self.width)

    def _raw(self, f, fit):
        coef, tree = fit
        e, forces = self._basis(f)
        predictions = forces @ coef
        members = predictions[:, :, 1:]
        spread = (
            1000 * np.sqrt(np.mean(np.var(members, axis=2), axis=1))
            if members.shape[2]
            else np.zeros(len(f.atoms))
        )
        distance = tree.query(f.x)[0]
        i, j, r, _ = neighbors(f.atoms, self.cutoff)
        local = [set() for _ in f.atoms]
        for a, b in zip(i[r < 3.2], j[r < 3.2], strict=True):
            local[a].add(int(b))
        atoms = [
            dict(
                index=k,
                element=symbol,
                spread=float(spread[k]),
                novelty=float(distance[k]),
                coordination=len(local[k]),
            )
            for k, symbol in enumerate(f.atoms.get_chemical_symbols())
        ]
        row = dict(
            id=f.id,
            group=f.parent,
            system=f.system,
            geometry=structure_hash(f.atoms),
            spread=float(np.sqrt(np.mean(spread**2))),
            novelty=float(distance.max()),
            atoms=atoms,
            energy=float(e @ coef[:, 0]),
            forces=predictions[:, :, 0].tolist(),
            calibrated=self._map is not None,
        )
        threshold = self.limits["force_meV_A"]
        if self._map:
            row["risk"], errors = self._map.predict(row)
        else:
            errors = np.sqrt(3) * (spread + threshold * distance / self.radius)
        errors = np.maximum(errors, 1e-8)
        for atom, error in zip(atoms, errors, strict=True):
            atom.update(
                predicted_error_meV_A=float(error),
                upper_meV_A=None if self._bound is None else float(self._bound * error),
                risk=float(error / (error + np.sqrt(3) * threshold)),
            )
        risk = np.array([a["risk"] for a in atoms])
        worst = int(risk.argmax())
        row.update(
            risk_max=float(risk.max()),
            risk_q90=float(np.quantile(risk, 0.9)),
            risk_mean=float(risk.mean()),
            worst_atom=worst,
            neighbors=sorted(local[worst]),
        )
        row.setdefault("risk", row["risk_max"])
        return row

    def predict(self, frame):
        if frame.role not in ("pool", "valid", "probe", "calibration"):
            raise ValueError("Only development predictions supported")
        row = self._raw(frame, self._fit)
        row.update(
            version=VERSION,
            model_id=self.summary["model_id"],
            independent_group=frame.parent not in self._groups and frame.id not in self._ids,
        )
        return row

    def _errors(self, f, label, pred):
        energy, forces = _reference(f, label)
        df = 1000 * (np.asarray(pred["forces"]) - forces)
        values = [
            1000 * abs(pred["energy"] - energy) / len(forces),
            float(np.sqrt(np.mean(df**2))),
            float(np.max(abs(df))),
        ]
        errors = dict(zip(LIMITS, values, strict=True))
        ratio = max(errors[k] / self.limits[k] for k in LIMITS)
        atoms = [
            dict(a, error_meV_A=float(err))
            for a, err in zip(pred["atoms"], np.linalg.norm(df, axis=1), strict=True)
        ]
        return dict(pred, **errors, ratio=float(ratio), failed=bool(ratio > 1), atoms=atoms)

    def observe(self, frame, label, prediction):
        if (
            frame.role not in ("pool", "valid", "probe")
            or prediction["model_id"] != self.summary["model_id"]
            or prediction["id"] != frame.id
            or prediction["group"] != frame.parent
            or prediction["geometry"] != structure_hash(frame.atoms)
        ):
            raise ValueError("Prediction does not match development frame or model")
        return self._errors(frame, label, prediction)


def reliability(records):
    """Empirical frame diagnostics. Interval coverage counts eligible groups once."""
    rows = sorted(records, key=lambda r: r["risk"])
    failed = sum(r["failed"] for r in rows)
    flagged = [r for r in rows if r["risk"] >= 0.5]
    true = sum(r["failed"] for r in flagged)
    calibrated = [r for r in rows if r["calibrated"]]
    widths = []
    covered = {}
    sizes = defaultdict(list)
    for r in rows:
        sizes[len(r["atoms"])].append(r)
        if not r["independent_group"] or r["atoms"][0]["upper_meV_A"] is None:
            continue
        for a in r["atoms"]:
            widths.append(a["upper_meV_A"])
            covered[r["group"]] = (
                covered.get(r["group"], True) and a["error_meV_A"] <= a["upper_meV_A"]
            )

    def rate(sample):
        return sum(r["failed"] for r in sample) / len(sample) if sample else None

    low = rows[: ceil(0.2 * len(rows))]
    return dict(
        frames=len(rows),
        groups=len({r["group"] for r in rows}),
        failures=failed,
        precision=true / len(flagged) if flagged else None,
        recall=true / failed if failed else None,
        false_negatives=failed - true,
        low_risk_false_negatives=sum(r["failed"] and r["risk"] < 0.5 for r in low),
        calibrated_frames=len(calibrated),
        brier=float(np.mean([(r["failed"] - r["risk"]) ** 2 for r in calibrated]))
        if calibrated
        else None,
        retained=[
            dict(fraction=q, failure_rate=rate(rows[: ceil(q * len(rows))]))
            for q in (0.2, 0.5, 0.8, 1.0)
        ],
        interval_groups=len(covered),
        coverage=sum(covered.values()) / len(covered) if covered else None,
        mean_width_meV_A=float(np.mean(widths)) if widths else None,
        by_size={
            str(size): dict(
                frames=len(sample),
                failure_rate=rate(sample),
                mean_risk=float(np.mean([r["risk"] for r in sample])),
            )
            for size, sample in sizes.items()
        },
    )
