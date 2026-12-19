"""Replay campaign decisions and check restarts, safety limits and label costs."""

from math import isclose
from pathlib import Path

from ..data.split import sha256
from ..physics.base import content_hash
from ..study.storage import inventory, read
from . import calibration, guard, lammps, resident
from . import revision as rev


def water_check(atoms, topology):
    from ..physics.water import infer_molecules

    try:
        if infer_molecules(atoms) != tuple(map(tuple, topology)):
            return "Water connectivity changed"
    except ValueError as exc:
        return str(exc)
    return None


def stable(row, volume, p):
    limit = p["max_volume_factor"]
    return (
        0 < row["temperature_K"] <= p["temperature_K"] * p["max_temperature_factor"]
        and 1 / limit <= row["volume_A3"] / volume <= limit
    )


def check_repair(path, item):
    evidence = read(path / "repair.json")
    trials = evidence["trials"]
    if len(trials) != 2 or {t["strategy"] for t in trials} != {"head", "full"}:
        raise ValueError("Incomplete repair comparison")
    for trial in trials:
        if (
            rev.repair_passes(
                item["incumbent"],
                trial["tuning"],
                trial["anchors"],
                evidence["previous_anchors"],
                trial["acquired"],
                evidence["previous_acquired"],
            )
            != trial["eligible"]
        ):
            raise ValueError("Invalid repair eligibility")
    choice = rev.choose_repair(trials)
    if (
        evidence["choice"] != choice["strategy"]
        or item["candidate"] != choice["tuning"]
        or item["repair_eligible"] != choice["eligible"]
        or (item["decision"] == "REVISED" and not choice["eligible"])
        or sha256(path / "trial.cmlff")
        != sha256(path / (choice["strategy"] + ".cmlff"))
    ):
        raise ValueError("Invalid repair selection")


def audit(out):
    out = Path(out)
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed campaign evidence")
    r = read(out / "campaign.json")
    protocol = read(out / "protocol.json")
    p = protocol["policy"]
    mixed = (
        p.get("precision") == "auto"
        and read(out / "precision.json")["selected"] == "mixed"
    )
    previous = None
    active = "initial.cmlff"
    labels = 0
    debit = 0.0
    status = "COMPLETED"
    origin = None
    graph = (
        read(out / "tuning.json")["graph"]
        if p.get("graph") == "auto"
        else p.get("graph")
    )
    kernel = p.get("resident_kernel", "classic")
    if kernel == "auto":
        kernel = resident.verify(out, protocol)
    skin = p.get("skin", 0.5)
    if p.get("skin") == "auto":
        scan = read(out / "skin.json")
        skin = lammps.choose_skin(scan["rows"])
        if scan["selected"] != skin:
            raise ValueError("Invalid skin selection")
    calibrated = "calibration" in p
    groups = set()
    if calibrated:
        calibration.check_receipt(
            out / "calibration.json", sha256(out / active), p["calibration"], groups
        )
    for i, item in enumerate(r["history"]):
        if status != "COMPLETED" or item["round"] != i or i >= p["segments"]:
            raise ValueError("Invalid round sequence")
        decision = item["decision"]
        if decision not in (
            "REVISED",
            "CONTINUE",
            "STOP_DRIFT",
            "STOP_STABILITY",
            "STOP_TOPOLOGY",
            "STOP_BUDGET",
            "STOP_UNSUPPORTED",
            "ROLLBACK",
        ):
            raise ValueError("Unknown decision")
        if decision not in ("REVISED", "CONTINUE"):
            status = decision
        if decision == "CONTINUE" and (
            item["start"]["trigger"]
            or item["end"]["trigger"]
            or (item["drift"] is not None and item["drift"] > p["drift_meV_atom"])
        ):
            raise ValueError("Unsafe continuation")
        path = out / f"round-{i}"
        if item != read(path / "decision.json") or item["model"] != sha256(
            out / active
        ):
            raise ValueError("Changed decision chain")
        if "volume_A3" in protocol:
            for key, source in (("end", "md"), ("trial_end", "trial")):
                if key not in item:
                    continue
                folder = path / source
                md = read(folder / "segment.json")
                args = md["key"]
                drift = item["drift" if source == "md" else "trial_drift"]
                passed = stable(md, protocol["volume_A3"], p)
                if p.get("fixed_water"):
                    from ase.io import read as read_dump

                    atom = read_dump(
                        folder / "end.dump",
                        format="lammps-dump-text",
                        specorder=["H", "O"],
                    )
                    error = water_check(atom, protocol["topology"])
                    if source == "md" and (
                        error != item["topology_error"]
                        or (decision == "STOP_TOPOLOGY") != bool(error and passed)
                    ):
                        raise ValueError("Wrong water topology decision")
                    if source == "trial" and (
                        error != item["trial_topology_error"]
                        or (error and decision == "REVISED")
                    ):
                        raise ValueError("Invalid revised topology")
                if p.get("cumulative_drift_meV_atom") is not None:
                    if origin is None or source == "trial":
                        origin = md["initial_eV_atom"]
                    cumulative = 1000 * abs(md["final_eV_atom"] - origin)
                    if source == "md" and (
                        item["cumulative"] != cumulative
                        or (
                            cumulative > p["cumulative_drift_meV_atom"]
                            and decision
                            not in ("STOP_DRIFT", "STOP_STABILITY", "STOP_TOPOLOGY")
                        )
                    ):
                        raise ValueError("Invalid cumulative drift")
                if (
                    source == "trial"
                    and decision == "REVISED"
                    and p.get("cumulative_drift_meV_atom") is not None
                    and cumulative > p["cumulative_drift_meV_atom"]
                ):
                    raise ValueError("Excessive trial drift")
                if (
                    args["ensemble"] != p["ensemble"]
                    or args["steps"] != p["steps"]
                    or args["dt"] != p["dt_fs"]
                    or args["temperature"] != p["temperature_K"]
                    or args["pressure_bar"] != p["pressure_bar"]
                    or args["resident"] != p["resident"]
                    or args["gpu"] != protocol["gpu"]
                    or args["binary"] != protocol["tools"]
                    or args["blocks"] != 1
                    or args["warmup"] != 0
                    or args["ranks"] != 1
                    or args["structure"] != item["start"]["geometry"]
                    or args["model"] != sha256(folder / "model.cmlff")
                    or (source == "md" and item["rate"] != md["median"])
                    or args.get("skin", 0.5) != skin
                    or args.get("resident_kernel", "classic") != kernel
                    or args["graph"] != graph
                    or args["mixed"] != mixed
                    or args["previous"] != previous
                    or args["model"]
                    != sha256(
                        path / "trial.cmlff" if source == "trial" else out / active
                    )
                    or args["seed"] != (p["seed"] - 1 + i) % 899999999 + 1
                    or drift != md["drift_meV_atom"]
                    or (drift is None) != (p["ensemble"] != "NVE")
                    or (
                        source == "md"
                        and (
                            (decision == "STOP_STABILITY") != (not passed)
                            or item["temperature_K"] != md["temperature_K"]
                            or item["volume_ratio"]
                            != md["volume_A3"] / protocol["volume_A3"]
                        )
                    )
                    or (source == "trial" and decision == "REVISED" and not passed)
                ):
                    raise ValueError("Invalid segment decision")
            if decision in ("CONTINUE", "REVISED"):
                previous = sha256(
                    path / ("trial" if decision == "REVISED" else "md") / "restart.bin"
                )
        if calibrated:
            for key in ("start", "end", "trial_end", "recheck"):
                if key not in item:
                    continue
                expected = (
                    sha256(path / "trial.cmlff")
                    if key in ("trial_end", "recheck")
                    else item["model"]
                )
                if key == "recheck":
                    calibration.check_receipt(
                        path / "calibration.json", expected, p["calibration"], groups
                    )
                calibration.check_prediction(item[key], expected, p["calibration"])
        if p.get("guard"):
            for key in ("start", "end", "trial_end"):
                if key in item and (key != "start" or i == 0 or item[key]["trigger"]):
                    guard.verify_row(item[key])
            if "acquired" in item:
                check_repair(path, item)
        if "acquired" in item:
            labels += 1
            acquisition = item["acquired"]
            if acquisition != "md-" + read(path / "proposals.json")[0]["geometry"]:
                raise ValueError("Wrong acquisition")
            receipt = read(out / "labels" / "target" / acquisition / "verified.json")
            point = receipt["point"]
            if (
                content_hash(point) != receipt["digest"]
                or point["binding"]["id"] != acquisition
                or point["binding"]["role"] != "pool"
                or decision not in ("REVISED", "ROLLBACK")
            ):
                raise ValueError("Invalid label receipt")
            if p["reference"]["engine"] == "qe":
                rev.check_qe(out, acquisition, point)
            debit += len(point["forces"]) * p["reference"]["cost"]
        elif decision in ("REVISED", "ROLLBACK"):
            raise ValueError("Missing acquisition")
        if item["decision"] == "REVISED":
            if (
                not rev.improves(item["incumbent"], item["candidate"])
                or item["recheck"]["trigger"]
                or item["trial_end"]["trigger"]
                or (
                    item["trial_drift"] is not None
                    and item["trial_drift"] > p["drift_meV_atom"]
                )
            ):
                raise ValueError("Unqualified development revision")
            active = f"round-{i}/trial.cmlff"
        if item["active"] != sha256(out / active):
            raise ValueError("Incorrect rollback or promotion")
    if (
        not r["history"]
        or status != r["status"]
        or (status == "COMPLETED" and len(r["history"]) != p["segments"])
        or not isclose(debit, r["debit"])
        or r["active"] != active
        or labels != r["label_calls"]
        or labels > p["max_labels"]
        or r["debit"] > p["max_cost"]
        or r["scope"] != "development"
        or r["application_validated"] is not False
    ):
        raise ValueError("Incorrect campaign receipt")
    return dict(verified=True, **r)
