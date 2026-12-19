"""Locked post-selection checks and equal-budget stored-label comparisons."""

from collections import defaultdict

import numpy as np
from ase import Atoms
from ase.io import iread

from compact_mlff.data.split import sha256

from . import models
from .benchmark import benchmark as benchmark
from .chemistry import compatible, geometry_key
from .comparison import metrics
from .deploy import open_model
from .inputs import load_inputs
from .methods import stored
from .report import audit
from .storage import inventory, read, write


def development_geometries(study, frames):
    """Include generated and MD proposals in the confirmation overlap screen."""
    known = {f.id: f.atoms for f in frames}
    for step in read(study / "report.json")["history"]:
        folder = study / f"iteration-{step['iteration']}"
        if "generation" in step:
            for name, data in read(folder / "generation.json")["structures"].items():
                known[name] = Atoms(**data)
        if "sampling" in step:
            data = read(folder / "sampling.json")
            binding = data["binding"]
            parent = known[binding["parent"]]
            for index, positions in enumerate(data["positions"]):
                a = parent.copy()
                a.positions = positions
                known[f"{binding['system']}-md-{binding['iteration']}-{index}"] = a
    return known.values()


def confirm(config, study, external, out, gpu=None):
    if out.exists() or out.resolve().is_relative_to(study.resolve()):
        raise ValueError("Use a fresh directory outside the study")
    revision = (study / "revision.json").is_file()
    science = (study / "science.json").is_file()
    auto = (study / "auto.json").is_file()
    if auto:
        from ..auto.workflow import verify_auto

        selection = verify_auto(study)
    elif science:
        from ..science.workflow import verify_campaign

        selection = verify_campaign(study)
    elif revision:
        from ..uncertainty.report import verify_revision

        selection = verify_revision(study)
    else:
        selection = audit(study)
    if not selection["winner"] or selection.get("scope") != "development":
        raise ValueError("Freeze an eligible development winner first")
    if science or auto:
        protocol = read(study / "protocol.json")
        contract = dict(plan={"files": protocol["inputs"]}, policy=protocol["policy"])
    elif revision:
        protocol = read(study / "protocol.json")
        contract = dict(plan=protocol["inputs"], policy=protocol["policy"])
    else:
        contract = read(study / "contract.json")
    cfg, frames, plan = load_inputs(config, check_engines=False)
    if contract["plan"]["files"] != plan["files"] or contract["policy"] != cfg:
        raise ValueError("Study inputs changed")
    method = cfg["methods"][cfg["target"]]
    method_id = (
        method["id"]
        if method["engine"] == "stored"
        else contract["methods"][cfg["target"]]
    )
    locked = sha256(study / "CONTENTS.json")
    seen = defaultdict(list)
    groups = {f.parent for f in frames}
    if revision or science or auto:
        geometries = [f.atoms for f in frames]
        for proposals in study.glob(
            "proposals.extxyz" if (science or auto) else "*/proposals.extxyz"
        ):
            geometries.extend(iread(proposals, format="extxyz"))
    else:
        geometries = development_geometries(study, frames)
    for geometry in geometries:
        seen[tuple(sorted(geometry.numbers))].append(geometry_key(geometry))
    predictions = []
    truth = {}
    filehash = sha256(external)
    with open_model(study / "model", gpu) as calc:
        for i, a in enumerate(iread(external, format="extxyz")):
            info = a.info
            system = info.get("system")
            group = info.get("group_id")
            if (
                info.get("role") != "confirmation"
                or any(
                    info.get(k, "confirmation") != "confirmation"
                    for k in ("split", "subset")
                )
                or info.get("method") != method_id
                or not isinstance(group, str)
                or not group
                or group in groups
                or system not in cfg["systems"]
                or not compatible(a, plan["domain"])
            ):
                raise ValueError(
                    "Invalid confirmation role, reference, source group, system or domain"
                )
            key = geometry_key(a)
            previous = seen[tuple(sorted(a.numbers))]
            if any(np.max(abs(key - other)) <= 1e-5 for other in previous):
                raise ValueError("Overlapping confirmation geometry")
            previous.append(key)
            ident = f"check-{i}"
            truth[ident] = stored(a, ident)
            if (
                truth[ident][1].shape != (len(a), 3)
                or not np.isfinite(truth[ident][0])
                or not np.isfinite(truth[ident][1]).all()
            ):
                raise ValueError("Invalid confirmation label")
            a.calc = None
            energy, forces = models.predict(calc, a)
            predictions.append(
                dict(
                    id=ident,
                    system=system,
                    group=group,
                    energy=energy,
                    forces=forces.tolist(),
                )
            )
    if {r["system"] for r in predictions} != set(cfg["systems"]):
        raise ValueError("Cover every declared system")
    if filehash != sha256(external) or locked != sha256(study / "CONTENTS.json"):
        raise ValueError("Inputs changed during comparison")
    result = metrics(predictions, truth)
    failures = {
        k: [
            name
            for name, v in vals.items()
            if name != "count" and v > cfg["accuracy"][name]
        ]
        for k, vals in result.items()
    }
    report = dict(
        status="MISSED_LIMITS" if any(failures.values()) else "MET_LIMITS",
        study=locked,
        model=selection["winner"]["sha256"],
        external=filehash,
        systems=result,
        failed=failures,
        application_validated=False,
    )
    write(out / "comparison.json", report)
    write(out / "predictions.json", predictions)
    write(out / "CONTENTS.json", inventory(out))
    return report


def verify(directory):
    if read(directory / "CONTENTS.json") != inventory(directory):
        raise ValueError("Evaluation evidence changed")
    if (directory / "comparison.json").exists():
        data = read(directory / "comparison.json")
        if data["application_validated"] or len(
            read(directory / "predictions.json")
        ) != sum(s["count"] for s in data["systems"].values()):
            raise ValueError("Invalid confirmation record")
        return dict(
            verified=True,
            status=data["status"],
            model=data["model"],
            systems=data["systems"],
        )
    data = read(directory / "benchmark.json")
    policy = read(directory / "protocol.json")
    frozen = read(directory / "frozen.json")
    if (
        len(frozen) != len(policy["strategies"]) * len(policy["seeds"])
        or data["application_validated"]
    ):
        raise ValueError("Invalid benchmark record")
    for row, raw in zip(data["rows"], frozen, strict=True):
        if any(row[k] != raw[k] for k in ("seed", "train", "strategy", "cost")):
            raise ValueError("Different frozen comparison")
    expected = {
        (seed, strategy)
        for seed in policy["seeds"]
        for strategy in policy["strategies"]
    }
    if {(r["seed"], r["strategy"]) for r in frozen} != expected:
        raise ValueError("Missing benchmark arm")
    if (
        policy.get("max_cost") is not None
        and policy["total_cost_per_arm"] > policy["max_cost"] + 1e-10
    ):
        raise ValueError("Benchmark exceeded budget")
    if len({row["cost"] for row in frozen}) != 1:
        raise ValueError("Unmatched costs")
    return dict(verified=True, summary=data["summary"])
