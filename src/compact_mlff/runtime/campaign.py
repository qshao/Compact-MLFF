"""Unified LAMMPS development campaign for verified automatic search winners."""

import fcntl
from math import isclose
from pathlib import Path

from ase.io import write as export

from ..auto.measure import errors
from ..auto.workflow import automate, settings, verify_auto
from ..data.split import sha256
from ..physics.base import content_hash
from ..study.bundle import device
from ..study.chemistry import geometry_key
from ..study.inputs import development_path, load_inputs
from ..study.schema import fields, number, read_config
from ..study.storage import inventory, read, verify, write
from . import calibration, guard, lammps
from . import revision as rev
from .bridge import Native


def config(file):
    raw = read_config(file)
    keys = ["study", "lmp", "plugin", "start", "radius", "spread_meV_A"]
    defaults = dict(
        guard=None,
        skin=0.5,
        resident=False,
        fixed_water=False,
        cumulative_drift_meV_atom=None,
        ensemble="NVE",
        graph=False,
        pressure_bar=1.0,
        precision="double",
        max_temperature_factor=4.0,
        max_volume_factor=1.5,
        segments=3,
        steps=50,
        dt_fs=0.25,
        temperature_K=300,
        seed=37123,
        drift_meV_atom=1.0,
        attempts=4,
        displacement_A=0.05,
        min_contact_A=0.5,
        epochs=5,
        max_labels=0,
        max_cost=0,
        replicas=[],
        blocks=3,
    )
    fields(raw, keys, [*defaults, "reference", "auto", "search", "calibration"])
    if ("auto" in raw) == ("search" in raw):
        raise ValueError("Specify one frozen auto directory or inline search policy")
    if "search" in raw and settings(raw["search"])["native_threads"]:
        raise ValueError("For native-timed search run study auto first")
    p = {**defaults, **raw}
    if (
        p["ensemble"] not in ("NVE", "NVT", "NPT")
        or (type(p["graph"]) != bool and p["graph"] != "auto")
        or p["precision"] not in ("double", "auto")
    ):
        raise ValueError("Invalid dynamics policy")
    if p["cumulative_drift_meV_atom"] is not None:
        number(p["cumulative_drift_meV_atom"], "cumulative_drift_meV_atom")
        if p["ensemble"] != "NVE":
            raise ValueError("Cumulative drift requires NVE")
    if not p["resident"] and (
        p["graph"] or p["ensemble"] != "NVE" or p["precision"] != "double"
    ):
        raise ValueError("Request resident dynamics")
    if p["precision"] == "auto" and ("reference" in p or "calibration" in p):
        raise ValueError("Require double for reference or calibrated campaigns")
    from math import isfinite

    if type(p["pressure_bar"]) not in (float, int) or not isfinite(p["pressure_bar"]):
        raise ValueError("Invalid pressure")
    for key in ("max_temperature_factor", "max_volume_factor"):
        number(p[key], key)
        if p[key] <= 1:
            raise ValueError("Invalid stability margin")
    if p["skin"] not in (0.5, "auto") or (p["resident"] and p["skin"] == "auto"):
        raise ValueError("Skin tuning requires nonresident integration")
    if p["guard"] is not None:
        p["guard"] = guard.settings(p["guard"])
        if p["precision"] != "double" or (
            p["guard"]["mode"] == "reactive" and p["fixed_water"]
        ):
            raise ValueError(
                "Physical guard needs double precision and a consistent topology policy"
            )
    if type(p["fixed_water"]) != bool:
        raise ValueError("Expected boolean fixed_water")
    if type(p["resident"]) is not bool:
        raise ValueError("resident must be boolean")
    for k in {"study", "auto", "lmp", "plugin"} & p.keys():
        p[k] = str((Path(file).resolve().parent / p[k]).resolve())
    for k in ["segments", "steps", "seed", "attempts", "epochs", "blocks"]:
        number(p[k], k, True)
    for k in [
        "radius",
        "spread_meV_A",
        "dt_fs",
        "temperature_K",
        "min_contact_A",
        "displacement_A",
        "drift_meV_atom",
    ]:
        number(p[k], k)
    if (
        not 0.01 <= p["displacement_A"] <= 0.5
        or p["min_contact_A"] < 0.35
        or p["seed"] >= 900000000
    ):
        raise ValueError("Invalid seed or displacement/contact limits")
    if p["ensemble"] == "NPT" and p["steps"] % 10:
        raise ValueError("NPT steps must be divisible by ten")
    if not isinstance(p["replicas"], list) or any(
        type(n) != int or not 1 <= n <= 8 for n in p["replicas"]
    ):
        raise ValueError("Invalid cubic replica counts")
    if "reference" in p:
        ref = p["reference"]
        if isinstance(ref, dict) and "provenance" in ref:
            fields(ref, ["engine", "cost", "provenance"])
            archive = read(
                development_path(Path(file).resolve().parent / ref["provenance"])
            )
            fields(archive, ["engine", "settings", "file_sha256"])
            if ref["engine"] != "qe" or archive["engine"] != "qe":
                raise ValueError("Require QE provenance")
            p["reference"] = dict(
                engine="qe", cost=ref["cost"], settings=archive["settings"]
            )
            p["archived_method"] = content_hash(archive)
        number(p["max_labels"], "max_labels", True)
        number(p["max_cost"], "max_cost")
    elif p["max_labels"] != 0 or p["max_cost"] != 0:
        raise ValueError("Require a reference for a nonzero budget")
    if "calibration" in p:
        calibration.configure(p, Path(file).resolve().parent)
    return p


def run(file, out, gpu=None, resume=False):
    p = config(file)
    if p["resident"] and gpu is None:
        raise ValueError("Use --gpu for resident dynamics")
    out = Path(out).resolve()
    if "auto" in p and out.is_relative_to(Path(p["auto"])):
        raise ValueError("Keep outputs outside the frozen automatic study")
    if resume and not (
        (out / "protocol.json").exists() or (out / "request.json").exists()
    ):
        raise ValueError("Missing campaign checkpoint")
    out.mkdir(parents=True, exist_ok=resume)
    with (out / "campaign.lock").open("a") as lock, device(gpu):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(out / "request.json", dict(policy=p, gpu=gpu))
        if "search" in p:
            search = out / "search"
            if not (search / "CONTENTS.json").exists():
                automate(
                    p["study"],
                    search,
                    p["search"],
                    gpu=gpu,
                    resume=(search / "protocol.json").exists(),
                )
            p = dict(p, auto=str(search))
        return execute(p, out, gpu)


def execute(p, out, gpu):
    auto = Path(p["auto"])
    result = verify_auto(auto)
    source = read(auto / "protocol.json")
    cfg, frames, plan = load_inputs(p["study"], check_engines=False)
    if (
        not result["winner"]
        or source["inputs"] != plan["files"]
        or cfg["scope"] != "development"
    ):
        raise ValueError("Need matching development study and winner")
    passport = verify(auto / "model")
    index = {f.id: f for f in frames}
    train = [index[k] for k in source["train"]]
    tune = [index[k] for k in source["tune"]]
    if p["start"] == "first" and train:
        p = dict(p, start=train[0].id)
    if (
        p["start"] not in source["train"]
        or not tune
        or any(f.role != "pool" for f in train + tune)
        or {f.parent for f in train} & {f.parent for f in tune}
        or len({f.parent for f in train}) < 2
        or source["train"] != passport["winner"]["train_ids"]
    ):
        raise ValueError(
            "Require disjoint training and tuning groups and a training start"
        )
    parent = index[p["start"]]
    current = parent.atoms.copy()
    topology = None
    if p["fixed_water"]:
        from ..physics.water import infer_molecules

        topology = infer_molecules(current)
    base = read(auto / "model" / passport["model"]["file"])
    if (
        base["spec"]["family"] not in ("radial", "angular", "message")
        or not base["prior"]["periodic"]
    ):
        raise ValueError("Choose a periodic radial, angular or message model")
    exe, plugin = Path(p["lmp"]), Path(p["plugin"])
    lib = plugin.with_name("libcompactmlff.so")
    protocol = dict(
        policy=p,
        volume_A3=current.get_volume(),
        topology=[list(t) for t in topology] if topology else None,
        gpu=gpu,
        inputs=plan["files"],
        auto=sha256(auto / "CONTENTS.json"),
        tools=lammps.tools(exe, plugin),
        calibration_hashes=[
            sha256(Path(f)) for f in p.get("calibration", {}).get("files", [])
        ],
        code={
            str(f.relative_to(Path(__file__).parents[1])): sha256(f)
            for f in Path(__file__).parents[1].rglob("*.py")
        },
    )
    write(out / "protocol.json", protocol)
    if (out / "CONTENTS.json").exists():
        return audit(out)
    book = rev.ledger(out, p, cfg, train, gpu)
    active = out / "initial.cmlff"
    rev.payload(active, base)
    args = dict(
        gpu=gpu,
        steps=p["steps"],
        resident=p["resident"],
        graph=p["graph"],
        ensemble=p["ensemble"],
        pressure_bar=p["pressure_bar"],
        dt=p["dt_fs"],
        temperature=p["temperature_K"],
        seed=p["seed"],
    )
    if p["skin"] == "auto":
        args["skin"] = lammps.tune_skin(out, exe, plugin, active, current, args)
    if p["graph"] == "auto":
        args["graph"] = lammps.tune_graph(out, exe, plugin, active, current, args)
    if p["precision"] == "auto":
        args["mixed"] = lammps.select_precision(out, exe, plugin, active, current, args)
    volume = current.get_volume()
    risk = rev.monitor(train, cfg)
    if "calibration" in p:
        c = p["calibration"]
        batches = calibration.partitions(c, frames, cfg["methods"][cfg["target"]]["id"])
        committee = calibration.members(auto, out)
        risk.bound = calibration.Bound(
            c, active, committee, lib, batches[0], out / "calibration.json"
        )
    scaling = {}
    for n in p["replicas"]:
        if len(current) * n**3 > 40000:
            raise ValueError("Replica exceeds native parity capacity")
        row = lammps.segment(
            out / f"scale-{n}",
            exe,
            plugin,
            active,
            current.repeat(n),
            **args,
            blocks=p["blocks"],
            warmup=10,
        )
        scaling[str(n)] = dict(
            atoms=row["atoms"], median=row["median"], rates=row["steps_per_second"]
        )
    origin = None
    snapshots = []
    history = []
    previous = None
    seen = [geometry_key(f.atoms) for f in frames]
    if "calibration" in p:
        seen.extend(geometry_key(a) for batch in batches for _, a in batch)
    status = "COMPLETED"
    for i in range(p["segments"]):
        folder = out / f"round-{i}"
        folder.mkdir(exist_ok=True)
        args["seed"] = (p["seed"] - 1 + i) % 899999999 + 1
        before = rev.inspect(current, parent, risk, p)
        if p["guard"] and i == 0:
            guard.monitor(current, current, parent, active, lib, p, before)
        record = dict(start=before, model=sha256(active), round=i)
        status = "CONTINUE"
        suspect = current
        if not before["trigger"]:
            md = lammps.segment(
                folder / "md", exe, plugin, active, current, **args, previous=previous
            )
            suspect = lammps.endpoint(folder / "md", current)
            after = rev.inspect(suspect, parent, risk, p)
            if p["guard"]:
                guard.monitor(suspect, current, parent, active, lib, p, after)
            record.update(end=after, drift=md["drift_meV_atom"], rate=md["median"])
            record.update(
                temperature_K=md["temperature_K"], volume_ratio=md["volume_A3"] / volume
            )
            if p["cumulative_drift_meV_atom"] is not None:
                if origin is None:
                    origin = md["initial_eV_atom"]
                record["cumulative"] = 1000 * abs(md["final_eV_atom"] - origin)
            if topology:
                record["topology_error"] = water_check(suspect, topology)
            if not stable(md, volume, p):
                status = "STOP_STABILITY"
            elif record.get("topology_error"):
                status = "STOP_TOPOLOGY"
            elif record["drift"] is not None and record["drift"] > p["drift_meV_atom"]:
                status = "STOP_DRIFT"
            elif (
                "cumulative" in record
                and record["cumulative"] > p["cumulative_drift_meV_atom"]
            ):
                status = "STOP_DRIFT"
            elif not after["trigger"]:
                current = suspect
                previous = folder / "md/restart.bin"
        if status == "CONTINUE" and (before["trigger"] or record["end"]["trigger"]):
            event = record.get("end", before)
            if p["guard"] and "physical" not in event:
                guard.monitor(suspect, current, parent, active, lib, p, event)
            options = rev.propose(
                suspect,
                parent,
                risk,
                p,
                seen.copy(),
                p["seed"] + i,
                event if p["guard"] else None,
            )
            if p["guard"]:
                options = guard.rank(options, event, p)
                export(
                    folder / "precursors.extxyz",
                    [*snapshots[-p["guard"]["window"] :], suspect.copy()],
                )
            rev.shortlist(folder, options)
            status = "STOP_UNSUPPORTED"
            if book and options:
                b, _ = options[0]
                if (
                    len(book.used) >= p["max_labels"]
                    or book.debit + len(b) * p["reference"]["cost"] > p["max_cost"]
                ):
                    status = "STOP_BUDGET"
                else:
                    acquired = rev.acquire(book, b, parent, risk)
                    export(folder / "addition.extxyz", acquired.atoms, format="extxyz")
                    write(
                        folder / "geometry.json",
                        dict(
                            numbers=b.numbers.tolist(),
                            positions=b.positions.tolist(),
                            cell=b.cell.array.tolist(),
                            group=parent.parent,
                        ),
                    )
                    train.append(acquired)
                    seen.append(geometry_key(b))
                    record.update(acquired=acquired.id)
                    with Native(active, lib) as calc:
                        old = errors(calc, tune, cfg["accuracy"])
                    if p["guard"]:
                        new, eligible = rev.repair(
                            folder, base, train, tune, lib, cfg, p, p["seed"] + i, old
                        )
                        record["repair_eligible"] = eligible
                    else:
                        new = rev.retrain(
                            folder, base, train, tune, lib, cfg, p, p["seed"] + i
                        )
                    record.update(incumbent=old, candidate=new)
                    status = "ROLLBACK"
                    if rev.improves(old, new) and record.get("repair_eligible", True):
                        revised = rev.monitor(train, cfg)
                        if "calibration" in p:
                            revised.bound = calibration.Bound(
                                c,
                                folder / "trial.cmlff",
                                committee,
                                lib,
                                batches[len(book.used)],
                                folder / "calibration.json",
                            )
                        support = rev.inspect(suspect, parent, revised, p)
                        record["recheck"] = support
                        if not support["trigger"]:
                            test = lammps.segment(
                                folder / "trial",
                                exe,
                                plugin,
                                folder / "trial.cmlff",
                                current,
                                **args,
                                previous=previous,
                            )
                            last = lammps.endpoint(folder / "trial", current)
                            check = rev.inspect(last, parent, revised, p)
                            if p["guard"]:
                                guard.monitor(
                                    last,
                                    current,
                                    parent,
                                    folder / "trial.cmlff",
                                    lib,
                                    p,
                                    check,
                                )
                            if topology:
                                record["trial_topology_error"] = water_check(
                                    last, topology
                                )
                            record.update(
                                trial_end=check, trial_drift=test["drift_meV_atom"]
                            )
                            if (
                                not check["trigger"]
                                and not record.get("trial_topology_error")
                                and stable(test, volume, p)
                                and (
                                    p["cumulative_drift_meV_atom"] is None
                                    or test["drift_meV_atom"]
                                    <= p["cumulative_drift_meV_atom"]
                                )
                                and (
                                    test["drift_meV_atom"] is None
                                    or test["drift_meV_atom"] <= p["drift_meV_atom"]
                                )
                            ):
                                risk = revised
                                active = folder / "trial.cmlff"
                                if p["guard"]:
                                    base = read(folder / "trial.json")
                                previous = folder / "trial/restart.bin"
                                current = last
                                origin = test["initial_eV_atom"]
                                status = "REVISED"
        record.update(decision=status, active=sha256(active))
        write(folder / "decision.json", record)
        history.append(record)
        if status in ("CONTINUE", "REVISED"):
            snap = current.copy()
            snap.info["model_sha256"] = record["active"]
            snapshots.append(snap)
        if status not in ("CONTINUE", "REVISED"):
            break
    if snapshots:
        export(out / "trajectory.extxyz", snapshots, format="extxyz")
    report = dict(
        status="COMPLETED" if status in ("CONTINUE", "REVISED") else status,
        active=str(active.relative_to(out)),
        history=history,
        scaling=scaling,
        label_calls=len(book.used) if book else 0,
        debit=book.debit if book else 0,
        scope="development",
        application_validated=False,
        uncertainty="group-calibrated neural force bound plus radial and distance guards"
        if "calibration" in p
        else "uncalibrated radial proxy and descriptor distance",
    )
    write(out / "campaign.json", report)
    write(out / "CONTENTS.json", inventory(out))
    return audit(out)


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
    skin = 0.5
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
                            and decision not in ("STOP_DRIFT", "STOP_STABILITY")
                        )
                    ):
                        raise ValueError("Invalid cumulative drift")
                if (
                    args["ensemble"] != p["ensemble"]
                    or args.get("skin", 0.5) != skin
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
                evidence = read(path / "repair.json")
                choice = next(
                    r for r in evidence["trials"] if r["strategy"] == evidence["choice"]
                )
                passed = (
                    rev.improves(item["incumbent"], choice["tuning"])
                    and choice["anchors"] <= evidence["previous_anchors"] * 1.01 + 1e-10
                    and choice["acquired"] < evidence["previous_acquired"]
                )
                if (
                    item["candidate"] != choice["tuning"]
                    or passed != item["repair_eligible"]
                    or passed != choice["eligible"]
                    or (decision == "REVISED" and not passed)
                ):
                    raise ValueError("Invalid repair")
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
        or r["application_validated"] is not False
    ):
        raise ValueError("Incorrect campaign receipt")
    return dict(verified=True, **r)
