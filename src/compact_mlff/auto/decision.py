"""Reconstruct search decisions, validate evidence and gate model export."""

from pathlib import Path

from ..data.split import sha256
from ..physics.base import content_hash
from ..science import grouped
from ..study.storage import inventory, read, verify, write
from . import search


def reject(row, p):
    failed = []
    if (
        p.get("race")
        and row["timing"]["lammps"]["drift_meV_atom"] > p["race"]["drift_meV_atom"]
    ):
        failed.append("LAMMPS drift")
    if row["ratio"] > 1:
        failed.append("tuning")
    if p.get("native_threads") and (
        not row["timing"]["parity"]["passed"]
        or row["timing"]["native_bytes"] > p["max_bytes"]
    ):
        failed.append("native")
    if row["p95_ms"] > p["max_ms"]:
        failed.append("latency")
    if row["bytes"] > p["max_bytes"]:
        failed.append("size")
    if row["peak_gpu_bytes"] > p["max_gpu_bytes"]:
        failed.append("memory")
    return failed


def decision(out, c, *, create=False):
    p = c["auto"]
    digest = content_hash(c)

    def fetch(name):
        d = read(out / (name + ".json"))
        if d["contract"] != digest or content_hash(d["result"]) != d["digest"]:
            raise ValueError("Trial binding mismatch")
        return d["result"]

    roles = c["roles"]
    for key in ("train", "pool", "tune", "valid"):
        ids = c[key]
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= roles.keys():
            raise ValueError("Invalid neural data split")
    if {roles[x] for x in c["pool"]} & {roles[x] for x in c["valid"]}:
        raise ValueError("Pool and validation share a source group")
    sets = [{roles[k] for k in c[key]} for key in ("train", "tune", "valid")]
    original = set(c["pool"]) - set(c["tune"])
    if "curation" in c:
        record = c["curation"]
        if (
            set(record["weights"]) != original
            or record["retained"] != c["train"]
            or record["after"] > record["before"] * (1 + record["tolerance"]) + 1e-10
        ):
            raise ValueError("Invalid training reduction")
    elif set(c["train"]) != original:
        raise ValueError("Invalid neural data split")
    if len(set.union(*sets)) != sum(map(len, sets)) or not set(
        c["train"] + c["tune"]
    ) <= set(c["pool"]):
        raise ValueError("Invalid neural data split")

    def check_metrics(record, ids):
        rows = record["rows"]
        if (
            [row["id"] for row in rows] != ids
            or any(row["group"] != roles[row["id"]] for row in rows)
            or any(
                record[k] != v
                for k, v in grouped.metrics(rows, c["policy"]["accuracy"]).items()
            )
        ):
            raise ValueError("Invalid evaluation metrics or source groups")

    active = c["recommendation"]["selected"]
    if (
        len(active) < 2
        or len(set(active)) != len(active)
        or not set(active) <= c["grid"].keys()
    ):
        raise ValueError("Invalid neural trial selection")
    for n, budget in enumerate(p["epochs"]):
        records = [fetch(f"round-{n}/{name}") for name in active]
        for name, result in zip(active, records, strict=True):
            row = result["measurement"]
            check_metrics(row["metrics"], c["tune"])
            if (
                row["name"] != name
                or row["ratio"] != row["metrics"]["ratio"]
                or row["spec"] != c["grid"][name]
                or result["model"]["spec"] != row["spec"]
            ):
                raise ValueError("Inconsistent trial measurement")
        if any(
            len(r["trace"]) != budget
            or r["measurement"]["model"] != content_hash(r["model"])
            for r in records
        ):
            raise ValueError("Incomplete training trial")
        active = search.promote([r["measurement"] for r in records], p["eta"])
    comp = fetch("finalists")
    rows = comp["rows"]
    synthetic = fetch("distillation")
    expected = set(
        sorted(
            active,
            key=lambda k: next(
                r["measurement"]["ratio"]
                for r in records
                if r["measurement"]["name"] == k
            ),
        )[:2]
    ) | {"compressed", "student"}
    if p.get("efficiency"):
        expected.add("pruned")
    if any(label["accepted"] for label in synthetic["labels"]):
        expected.add("distilled")
    if (
        len(rows) != len(expected)
        or {r["name"] for r in rows} != expected
        or len(synthetic["labels"]) != len(synthetic["geometries"])
    ):
        raise ValueError("Incomplete finalist or teacher records")
    for row in rows:
        check_metrics(row["metrics"], c["tune"])
        if (
            row["name"] in ("compressed", "pruned")
            and "max_compression_delta_eV_A" not in row
        ):
            raise ValueError("Missing compression check")
        if (
            len(row["seed_ratios"]) != len(p["seeds"])
            or row["seed_ratios"][0] != row["metrics"]["ratio"]
        ):
            raise ValueError("Incomplete seed measurements")
        if p.get("efficiency") and row.get("utility") != search.utility(row):
            raise ValueError("Inconsistent efficiency decision")
        rejected = reject(row, p)
        if row.get("max_compression_delta_eV_A", 0) > p["compression_tolerance"]:
            rejected.append("compression")
        if rejected != row["rejected"] or row["ratio"] != max(row["seed_ratios"]):
            raise ValueError("Invalid candidate eligibility")
    frontier = search.pareto(rows)
    if any(comp[k] != v for k, v in frontier.items()):
        raise ValueError("Inconsistent Pareto set")
    selected = frontier["recommendations"].get(p["objective"])
    key = selected or min(rows, key=lambda r: r["ratio"])["name"]
    model = fetch("locked")
    record = next(r for r in rows if r["name"] == key)
    if content_hash(model) != record["model"] or model["prior"] != fetch("prior"):
        raise ValueError("Changed frozen model")
    validation = fetch("validation")
    check_metrics(validation, c["valid"])
    labels = synthetic["labels"]
    if any(
        r["role"] != "teacher"
        or r["parent"] not in c["train"]
        or r["accepted"]
        != (
            r["spread_eV_A"] <= p["spread_limit"]
            and r["novelty"] <= p["distance_limit"]
        )
        for r in labels
    ):
        raise ValueError("Unsound teacher attribution")
    failed = []
    if not selected:
        failed.append("search")
    if validation["ratio"] > 1:
        failed.append("validation")
    if not fetch("physics")["passed"]:
        failed.append("physics")
    if any(r["reference_issue"] for r in fetch("reference")):
        failed.append("reference")
    if any(not row["passed"] for row in fetch("application").values()):
        failed.append("application")
    if any(not fetch(f"md-{i}")["passed"] for i in range(len(sets[-1]))):
        failed.append("dynamics")
    scaling = fetch("scaling")
    if any(
        r["p95_ms"] > p["max_ms"]
        or r["peak_gpu_bytes"]
        + (record["parameter_bytes"] if c["hardware"].startswith("cuda") else 0)
        > p["max_gpu_bytes"]
        or r["md_delta_meV_atom"] > c["options"]["max_drift_meV_atom"]
        for r in scaling
    ):
        failed.append("scaling")
    winner = None
    folder = out / "model"
    if not failed:
        path = folder / "potential.json"
        if create:
            write(path, model)
        if read(path) != model or path.stat().st_size != record["bytes"]:
            raise ValueError("Export mismatch")
        meta = dict(
            family="auto",
            file=path.name,
            sha256=sha256(path),
            bytes=path.stat().st_size,
        )
        from ..science.bundle import passport

        expected = passport(out, c, key, meta, c["train"])
        if create:
            write(folder / "passport.json", expected)
            write(folder / "CONTENTS.json", inventory(folder))
        if verify(folder) != expected:
            raise ValueError("Invalid neural passport")
        winner = expected["winner"]
    elif folder.exists():
        raise ValueError("Ineligible export")
    return dict(
        scope="development",
        status="NO_MATCH" if failed else "DEVELOPMENT_MATCH",
        failed=failed,
        application_validated=False,
        protocol=digest,
        selected=selected,
        evaluated=key,
        winner=winner,
        stored_calls=c["stored_calls"],
        live_calls=0,
        accepted_teacher_labels=sum(r["accepted"] for r in labels),
        metrics=validation["systems"],
        **frontier,
    )


def verify_auto(out):
    out = Path(out)
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed neural campaign")
    c = read(out / "protocol.json")
    result = decision(out, c)
    if result != read(out / "auto.json"):
        raise ValueError("Changed neural decision")
    return dict(verified=True, **result)
