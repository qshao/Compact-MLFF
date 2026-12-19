"""Unified LAMMPS development campaign for verified automatic search winners."""

import fcntl
import os
from pathlib import Path

from ase.io import write as export

from ..auto.measure import errors
from ..auto.workflow import automate, verify_auto
from ..data.split import sha256
from ..study.bundle import device
from ..study.chemistry import geometry_key
from ..study.inputs import load_inputs
from ..study.storage import inventory, read, verify, write
from . import calibration, guard, lammps, resident
from . import revision as rev
from .bridge import Native
from .campaign_audit import audit, stable, water_check
from .campaign_config import config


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
    if p["resident_kernel"] == "auto":
        protocol["device_id"] = os.environ["CUDA_VISIBLE_DEVICES"]
        protocol["resident_candidates"] = list(resident.KERNELS)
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
    if p["skin"] != "auto":
        args["skin"] = p["skin"]
    if p["graph"] == "auto":
        args["graph"] = True
    if p["resident_kernel"] == "auto":
        args["resident_kernel"] = resident.probe(
            out, exe, plugin, active, current, args
        )
    elif p["resident_kernel"] != "classic":
        args["resident_kernel"] = p["resident_kernel"]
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
            elif (
                record["drift"] is not None
                and record["drift"] > p["drift_meV_atom"]
                or (
                    "cumulative" in record
                    and record["cumulative"] > p["cumulative_drift_meV_atom"]
                )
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
