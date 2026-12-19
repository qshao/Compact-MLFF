"""One recipe for coverage analysis, model selection, MD and evidence checks."""

import fcntl
from pathlib import Path

from ase.io import read as load
from ase.io import write as export

from ..auto.measure import errors
from ..auto.workflow import automate, settings, split, verify_auto
from ..data.split import sha256
from ..runtime import campaign, lammps
from ..science.grouped import metrics
from ..science.potential import Fits
from ..science.workflow import prepare
from ..study.schema import fields, number, read_config
from ..study.storage import inventory, read, write
from . import coverage, extensions, report
from .statistics import estimate


def recipe(file):
    file = Path(file).resolve()
    raw = read_config(file)
    fields(
        raw,
        ["study", "output"],
        [
            "coverage",
            "history",
            "search",
            "campaign",
            "precision",
            "burn_in",
            "observables",
            "backends",
            "gpu",
        ],
    )

    def path(value):
        return str((file.parent / value).resolve())

    p = dict(
        raw,
        study=path(raw["study"]),
        output=path(raw["output"]),
        coverage=coverage.options(raw.get("coverage", {})),
    )
    if "gpu" in p and (
        type(p["gpu"]) != int or p["gpu"] not in (0, 1) or "search" not in p
    ):
        raise ValueError("GPU requires neural search and a physical GPU index")
    if "history" in p:
        p["history"] = path(p["history"])
        if "search" not in p or Path(p["history"]).is_relative_to(p["output"]):
            raise ValueError("Keep neural history outside the project output")
    if "search" in p:
        s = p["search"]
        if not isinstance(s, dict) or "curation" in s or s.get("native_threads"):
            raise ValueError(
                "Configure coverage and optional LAMMPS timing at project level"
            )
        if s.get("race"):
            for k in ("plugin", "lmp"):
                s["race"][k] = path(s["race"][k])
        settings(s)
    if "campaign" in p:
        md = p["campaign"]
        if (
            "search" not in p
            or not isinstance(md, dict)
            or {"search", "auto", "study"} & set(md)
        ):
            raise ValueError("Campaign consumes this project's neural search")
        if {"coordination", "donated_bonds"} & set(p.get("precision", {})):
            if not md.get("fixed_water", True):
                raise ValueError("Water observables require fixed water monitoring")
            md["fixed_water"] = True
        if md.get("resident") and "gpu" not in p:
            raise ValueError("Specify a physical GPU for resident execution")
        for k in ("lmp", "plugin"):
            md[k] = path(md[k])
        if "calibration" in md:
            md["calibration"]["files"] = [path(v) for v in md["calibration"]["files"]]
        if "provenance" in md.get("reference", {}):
            md["reference"]["provenance"] = path(md["reference"]["provenance"])
    elif {"precision", "burn_in", "observables"} & set(p):
        raise ValueError("Sampling analysis requires a campaign")
    for key in ("backends", "observables", "precision"):
        if not isinstance(p.get(key, {}), dict):
            raise ValueError("Expected mapping for " + key)
    if type(p.get("burn_in", 0)) != int or p.get("burn_in", 0) < 0:
        raise ValueError("Invalid burn-in")
    for key, v in p.get("precision", {}).items():
        if key not in (
            "pressure_bar",
            "temperature_K",
            "volume_A3",
            "density_g_ml",
            "coordination",
            "donated_bonds",
        ):
            raise ValueError("Unknown observable")
        number(v, key)
    return p


def preflight(file):
    p = recipe(file)
    if not Path(p["study"]).is_file():
        raise ValueError("Study configuration not found")
    deps = extensions.dependencies(p)
    if p.get("search", {}).get("race"):
        from ..runtime.race import preflight as race_preflight

        deps["timing"] = race_preflight(p["search"]["race"])
    if "campaign" in p:
        md = p["campaign"]
        deps["binaries"] = lammps.tools(Path(md["lmp"]), Path(md["plugin"]))
    return deps


def statistics(out, p, history):
    import numpy as np

    from ..physics.water import infer_molecules
    from ..science.probes import water_observations

    rows = [h for h in history if h["decision"] in ("CONTINUE", "REVISED")]
    if not rows:
        return dict(status="NO_SAMPLES")
    frames = load(out / "trajectory.extxyz", index=":")
    if len(rows) != len(frames):
        raise ValueError("Trajectory length mismatch")
    start = max(
        [0] + [j for j, h in enumerate(rows) if h["decision"] == "REVISED"]
    ) + p.get("burn_in", 0)
    frames = frames[start:]
    if not frames:
        return dict(status="NO_SAMPLES")
    values = []
    for h, a in zip(rows[start:], frames, strict=True):
        if a.info.get("model_sha256") != h["active"]:
            raise ValueError("Trajectory model differs from the accepted decision")
        folder = "trial" if h["decision"] == "REVISED" else "md"
        row = read(out / f"round-{h['round']}" / folder / "segment.json")
        row["density_g_ml"] = float(
            a.get_masses().sum() * 1.66053906660 / row["volume_A3"]
        )
        if {"coordination", "donated_bonds"} & set(p.get("precision", {})):
            topo = infer_molecules(a)
            ox = a[[t[0] for t in topo]]
            if (
                len(ox) < 2
                or 0.5 / np.linalg.norm(a.cell.reciprocal(), axis=1).max() < 3.5
            ):
                raise ValueError("Water box too small")
            row["coordination"] = float(
                (ox.get_all_distances(mic=True) < 3.5).sum() / len(ox) - 1
            )
            row["donated_bonds"] = water_observations(a, [a], topo)[
                "mean_donated_bonds"
            ]
        values.append(row)
    checks = {
        key: estimate([v[key] for v in values], target)
        for key, target in p.get("precision", {}).items()
    }
    checks.update(
        {
            "plugin/" + k: v
            for k, v in extensions.series(frames, p.get("observables", {})).items()
        }
    )
    return dict(
        status=(
            "PRECISION_MET"
            if all(v["converged"] for v in checks.values())
            else "MORE_SAMPLING"
        )
        if checks
        else "NOT_REQUESTED",
        checks=checks,
        discarded=start,
    )


def run(file, resume=False):
    p = recipe(file)
    deps = preflight(file)
    if deps["required_actions"]:
        raise ValueError(str(deps["required_actions"]))
    out = Path(p["output"])
    if resume and not (out / "request.json").is_file():
        raise ValueError("Missing project checkpoint")
    out.mkdir(parents=True, exist_ok=resume)
    with (out / "project.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeds = p.get("search", {}).get("seeds", [17, 41])
        protocol, pool, valid, frames = prepare(p["study"], dict(seeds=seeds))
        train, tune = split(pool, seeds[0])
        write(
            out / "request.json",
            dict(
                policy=p,
                dependencies=deps,
                inputs=protocol["inputs"],
                source=sha256(file),
                code={
                    str(f.relative_to(Path(__file__).parents[1])): sha256(f)
                    for f in Path(__file__).parents[1].rglob("*.py")
                },
            ),
        )
        if (out / "CONTENTS.json").exists():
            return verify(out)
        report.dashboard(out, "Mapping environments")
        record = coverage.analyze(train, tune, valid, frames, protocol, p["coverage"])
        keep = [f for f in train if f.id in record["retained"]]
        cfg = protocol["policy"]
        proposal, trace = coverage.ascend(keep, frames, record, cfg["cutoff"])
        record["ascent"] = trace
        if proposal is not None:
            export(out / "proposal.extxyz", proposal)
        write(out / "coverage.json", record)
        alternatives = {}
        for name, options in p.get("backends", {}).items():
            calc = extensions.entry("backend", name).load()(keep, options)
            alternatives[name] = errors(calc, tune, cfg["accuracy"])
        write(out / "alternatives.json", alternatives)
        report.dashboard(out, "Training and checking models")
        if "search" in p:
            folder = out / "auto"
            decision = automate(
                p["study"],
                folder,
                dict(p["search"], curation=p["coverage"]),
                database=p.get("history"),
                gpu=p.get("gpu"),
                resume=(folder / "protocol.json").exists(),
            )
            if read(folder / "protocol.json")["train"] != record["retained"]:
                raise ValueError("Training lineage changed")
            status = decision["status"]
        else:
            fits = Fits(keep, cfg["cutoff"])
            arm = protocol["arms"]["wide"]
            spec = fits.fit(keep, arm)
            write(out / "baseline.json", spec)
            scores = metrics(fits.errors(valid, spec, arm), cfg["accuracy"])
            write(out / "validation.json", scores)
            status = (
                "BASELINE_SCREEN"
                if max(scores["ratio"], record["after"]) <= 1
                else "NO_MATCH"
            )
        if "campaign" in p and status == "DEVELOPMENT_MATCH":
            report.dashboard(out, "Sampling with LAMMPS")
            md = out / "md"
            write(
                out / "campaign-input.json",
                dict(p["campaign"], study=p["study"], auto=str(out / "auto")),
            )
            receipt = campaign.run(
                out / "campaign-input.json",
                md,
                p.get("gpu"),
                (md / "request.json").exists(),
            )
            stats = statistics(md, p, receipt["history"])
            write(out / "statistics.json", stats)
            if receipt["status"] != "COMPLETED":
                status = receipt["status"]
            elif stats["status"] in ("MORE_SAMPLING", "NO_SAMPLES"):
                status = stats["status"]
        result = derive(out, status)
        write(out / "project.json", result)
        report.summary(out, result)
        report.dashboard(out, status)
        write(out / "CONTENTS.json", inventory(out))
        return verify(out)


def derive(out, status):
    record = read(out / "coverage.json")
    review = sum(v["review"] for v in record["labels"].values())
    missing = sum(r["missing"] for r in record["gaps"])
    actions = []
    if review:
        actions.append(
            "Inspect flagged labels and reference convergence before retraining."
        )
    if missing:
        actions.append(
            "Rank unused pool structures by uncovered neighborhoods for reference labeling."
        )
    if status == "NO_MATCH":
        actions.append(
            "Compare model capacity and reference residuals on fresh development groups."
        )
    if status == "STOP_TOPOLOGY":
        actions.append(
            "Inspect the retained failed endpoint for proton sharing or changed water connectivity."
        )
    if status.startswith("STOP") or status == "ROLLBACK":
        actions.append(
            "Inspect the last monitored segment and revision decision before continuing."
        )
    if status in ("MORE_SAMPLING", "NO_SAMPLES"):
        actions.append("Collect more stationary samples at fixed model identity.")
    if not actions:
        actions.append(
            "Confirm the locked candidate on independent data before application use."
        )
    return dict(
        status=status,
        review=review,
        missing=missing,
        actions=actions,
        retained=len(record["retained"]),
        original=len(record["weights"]),
        scope="development",
        application_validated=False,
    )


def verify(out):
    out = Path(out)
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed portfolio evidence")
    record = read(out / "coverage.json")
    if (
        set(record["protected"]) & set(record["weights"])
        or not set(record["retained"]) <= set(record["weights"])
        or record["after"] > record["before"] * (1 + record["tolerance"]) + 1e-10
    ):
        raise ValueError("Invalid coverage partition")
    p = read(out / "request.json")["policy"]
    if "search" in p:
        status = verify_auto(out / "auto")["status"]
        protocol = read(out / "auto/protocol.json")
        if (
            protocol["train"] != record["retained"]
            or protocol["inputs"] != read(out / "request.json")["inputs"]
            or protocol["curation"]
            != {k: v for k, v in record.items() if k != "ascent"}
        ):
            raise ValueError("Mismatched coverage and search records")
        if status == "DEVELOPMENT_MATCH" and "campaign" in p:
            md = campaign.audit(out / "md")
            md_protocol = read(out / "md/protocol.json")
            if (
                md_protocol["auto"] != sha256(out / "auto/CONTENTS.json")
                or md_protocol["inputs"] != protocol["inputs"]
            ):
                raise ValueError("Campaign belongs to a different model search")
            stats = read(out / "statistics.json")
            sampling = stats["status"]
            if sampling != "NO_SAMPLES":
                keys = set(p.get("precision", {})) | {
                    "plugin/" + k for k in p.get("observables", {})
                }
                if keys != set(stats["checks"]) or sampling != (
                    "NOT_REQUESTED"
                    if not keys
                    else "PRECISION_MET"
                    if all(v["converged"] for v in stats["checks"].values())
                    else "MORE_SAMPLING"
                ):
                    raise ValueError("Invalid convergence receipt")
            if md["status"] != "COMPLETED":
                status = md["status"]
            elif sampling in ("MORE_SAMPLING", "NO_SAMPLES"):
                status = sampling
    else:
        status = (
            "BASELINE_SCREEN"
            if max(read(out / "validation.json")["ratio"], record["after"]) <= 1
            else "NO_MATCH"
        )
    result = derive(out, status)
    if read(out / "project.json") != result:
        raise ValueError("Inconsistent project decision")
    return result
