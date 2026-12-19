"""Group split-conformal bounds for the exact deployed FP64 neural model."""

from math import ceil

import numpy as np
from ase.io import iread

from ..data.split import sha256
from ..study.chemistry import domain, geometry_key
from ..study.inputs import development_path
from ..study.schema import fields, number
from ..study.storage import read, write
from .bridge import Native
from .revision import payload


def configure(p, root):
    c = p["calibration"]
    fields(c, ["files", "coverage", "limit_meV_A", "floor_meV_A"], ["contact_A"])
    if "contact_A" in c:
        number(c["contact_A"], "contact_A")
    for key in ("coverage", "limit_meV_A", "floor_meV_A"):
        number(c[key], key)
    files = c["files"]
    if (
        c["coverage"] >= 1
        or not isinstance(files, list)
        or len(files) != 1 + min(p["max_labels"], p["segments"])
    ):
        raise ValueError(
            "Supply one disjoint calibration file per possible model, coverage below one"
        )
    c["files"] = [str(development_path(root / f)) for f in files]
    if len(set(c["files"])) != len(files):
        raise ValueError("Calibration files must be distinct")


def quantile(scores, coverage):
    rank = ceil((len(scores) + 1) * coverage)
    if not scores or rank > len(scores):
        raise ValueError(
            "Insufficient independent calibration groups for a finite bound"
        )
    if not np.isfinite(list(scores.values())).all() or min(scores.values()) < 0:
        raise ValueError("Invalid group score")
    return sorted(scores.values())[rank - 1]


def partitions(c, frames, target):
    used = {f.parent for f in frames}
    known = [geometry_key(f.atoms) for f in frames]
    identity = domain(frames[0].atoms)
    result = []
    for file in c["files"]:
        batch = []
        groups = set()
        for a in iread(file, format="extxyz"):
            group = a.info.get("group_id")
            if (
                not isinstance(group, str)
                or not group.strip()
                or group in used
                or a.info.get("role") != "calibration"
                or a.info.get("scope", "development") != "development"
                or any(
                    a.info.get(k, "calibration") != "calibration"
                    for k in ("split", "subset")
                )
                or a.info.get("method") != target
                or a.info.get("units") != "ase"
                or a.info.get("converged") is not True
                or domain(a) != identity
                or len(a) != len(frames[0].atoms)
            ):
                raise ValueError(
                    "Expected disjoint converged calibration groups with matching method, state and ASE units"
                )
            key = geometry_key(a)
            if any(np.max(abs(key - k)) <= 1e-5 for k in known):
                raise ValueError("Repeated calibration geometry")
            known.append(key)
            if (
                a.calc is None
                or "forces" not in a.calc.results
                or not np.isfinite(a.get_forces()).all()
            ):
                raise ValueError("Missing calibration forces")
            groups.add(group)
            batch.append((group, a))
        quantile(dict.fromkeys(groups, 0.0), c["coverage"])
        used.update(groups)
        result.append(batch)
    return result


def members(auto, out):
    # Fixed ordering. Trial seeds trained on the same training split, with
    # no selection by calibration outcomes or validation performance.
    paths = []
    for file in sorted((auto / "trials").glob("*.json")):
        model = read(file)["result"]["model"]
        if model["spec"]["family"] not in ("angular", "radial", "message"):
            continue
        path = out / ("member-" + file.stem + ".cmlff")
        try:
            payload(path, model)
        except ValueError as exc:
            if "Unsupported native" in str(exc):
                continue
            raise
        if sha256(path) not in {sha256(p) for p in paths}:
            paths.append(path)
        if len(paths) == 3:
            break
    if len(paths) < 2:
        raise ValueError("Need two distinct exportable neural trials for calibration")
    return paths


class Bound:
    def __init__(self, policy, active, committee, lib, batch, receipt):
        self.policy = policy
        self.models = [Native(path, lib) for path in [active, *committee]]
        scores = {}
        for group, a in batch:
            predicted, scale = self.estimate(a)
            error = 1000 * np.linalg.norm(predicted - a.get_forces(), axis=1)
            scores[group] = max(scores.get(group, 0.0), float((error / scale).max()))
        self.factor = quantile(scores, policy["coverage"])
        self.digest = sha256(active)
        write(
            receipt,
            dict(
                model=self.digest,
                committee=[sha256(p) for p in committee],
                group_scores=scores,
                contact_A=policy.get("contact_A"),
                factor=self.factor,
                coverage=policy["coverage"],
                units="meV/angstrom",
                scope="exchangeable groups only",
            ),
        )

    def estimate(self, a):
        b = a.copy()
        values = []
        for calc in self.models:
            b.calc = calc
            values.append(b.get_forces())
        spread = 1000 * np.linalg.norm(np.std(values, axis=0), axis=1)
        scale = np.maximum(spread, self.policy["floor_meV_A"])
        if "contact_A" in self.policy:
            scale *= contact_scale(a, self.policy["contact_A"])
        return values[0], scale

    def upper(self, a):
        return self.factor * self.estimate(a)[1]


def check_receipt(path, model, c, used):
    record = read(path)
    scores = record["group_scores"]
    if (
        record["model"] != model
        or record["coverage"] != c["coverage"]
        or record.get("contact_A") != c.get("contact_A")
        or len(set(record["committee"])) < 2
        or used.intersection(scores)
        or record["factor"] != quantile(scores, c["coverage"])
    ):
        raise ValueError("Invalid neural calibration record")
    used.update(scores)


def check_prediction(row, model, c):
    upper = row["neural_upper_meV_A"]
    if (
        row["neural_model"] != model
        or not 0 <= upper < np.inf
        or (upper > c["limit_meV_A"] and not row["trigger"])
    ):
        raise ValueError("Invalid neural monitor prediction")


def contact_scale(atoms, radius):
    from ase.neighborlist import neighbor_list

    i, d = neighbor_list("id", atoms, radius)
    counts = np.bincount(i, weights=(1 - d / radius) ** 2, minlength=len(atoms))
    return np.sqrt(1 + counts)
