"""Append-only local model snapshots and atomic development selection."""

import fcntl, shutil, tempfile
from pathlib import Path
from contextlib import contextmanager
from ..study.storage import read, write, inventory, verify
from ..physics.base import content_hash
from ..study.deploy import open_model
from ..study.inputs import load_inputs
from ..study.report import audit
from ..uncertainty.report import verify_revision
from .domain import assess, fit_domain
from .checks import validate, evaluate
from .ingest import dataset


@contextmanager
def locked(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def snapshot(root, key):
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid version")
    path = root / key
    if content_hash(inventory(path)) != key:
        raise ValueError("Modified registry snapshot")
    verify(path / "model")
    return path


def compare(checks, trial, current=None):
    failed = []
    for k, row in trial.items():
        tol = checks[k].get("regression", 0.0)
        if not 0 <= tol < float("inf"):
            raise ValueError("Invalid regression allowance")
        if not row["passed"] or (current and row["value"] > current[k]["value"] + tol):
            failed.append(k)
    return failed


def promote(root, run, data, policy):
    root, run, data = map(Path, (root, run, data))
    if root.resolve().is_relative_to(data.resolve()) or root.resolve().is_relative_to(
        run.resolve()
    ):
        raise ValueError("Keep registry outside immutable inputs and run")
    if set(policy) - {"radius", "checks", "require_interval"}:
        raise ValueError("Unknown review policy field")
    manifest = dataset(data)
    cfg, frames, plan = load_inputs(data / "study.yaml")
    passport = verify(run / "model")
    if (
        not manifest["ready"]
        or passport["scope"] != "development"
        or passport["reference"] != cfg["methods"]
    ):
        raise ValueError("Require matching stored development method")
    winner = passport["winner"]
    if (run / "auto.json").exists():
        from ..auto.workflow import verify_auto

        verify_auto(run)
        source = {"files": read(run / "protocol.json")["inputs"]}
        train_ids = winner["train_ids"]
    elif (run / "science.json").exists():
        from ..science.workflow import verify_campaign

        verify_campaign(run)
        source = {"files": read(run / "protocol.json")["inputs"]}
        train_ids = winner["train_ids"]
    elif (run / "revision.json").exists():
        verify_revision(run)
        source = read(run / "protocol.json")["inputs"]
        train_ids = winner["train_ids"]
    else:
        audit(run)
        source = read(run / "contract.json")["plan"]
        train_ids = read(run / f"iteration-{winner['iteration']}" / "dataset.json")["train"]
    if plan["files"] != source["files"] or plan["domain"] != passport["domain"]:
        raise ValueError("Study differs from data manifest")
    cases = [f.atoms for f in frames if f.role == "valid"]
    train = [f.atoms for f in frames if f.role == "pool" and f.id in train_ids]
    if len(train) != len(train_ids):
        raise ValueError("Missing training records")
    profile = fit_domain(train, cfg["cutoff"], policy["radius"])
    checks = policy["checks"]
    support = [
        assess(
            a,
            profile,
            passport["domain"],
            require_interval=policy.get("require_interval", False),
        )
        for a in cases
    ]
    with locked(root):
        state = read(root / "state.json") if (root / "state.json").exists() else dict(history=[])
        baseline = None
        if state["history"]:
            old = snapshot(root, state["history"][-1])
            prev = read(old / "deployment.json")
            if (
                prev["policy"] != policy
                or prev["validation"] != plan["files"]["sample/valid"]
                or prev["method"] != cfg["methods"]
                or prev["settings"] != manifest["recipe"].get("settings", {})
            ):
                raise ValueError("Freeze validation, policy and method within a registry")
            with open_model(old / "model") as calc:
                baseline = validate(calc, cases, checks)
            if baseline != prev["metrics"]:
                raise ValueError("Prior checks changed. Review environment or plugins.")
        with open_model(run / "model") as calc:
            trial = validate(calc, cases, checks)
        failed = compare(checks, trial, baseline)
        if any(row["decision"] != "supported" for row in support):
            failed.append("domain")
        record = dict(
            policy=policy,
            validation=plan["files"]["sample/valid"],
            method=cfg["methods"],
            settings=manifest["recipe"].get("settings", {}),
            metrics=trial,
            baseline=baseline,
            failed=failed,
            train_ids=train_ids,
            support=support,
            profile=profile,
            scope="development",
            application_validated=False,
        )
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "snapshot"
            shutil.copytree(run / "model", folder / "model")
            if verify(folder / "model") != passport:
                raise ValueError("Model changed during review")
            write(folder / "deployment.json", record)
            write(folder / "manifest.json", manifest)
            write(folder / "inputs.json", read(data / "CONTENTS.json"))
            key = content_hash(inventory(folder))
            if not (root / key).exists():
                folder.rename(root / key)
            snapshot(root, key)
        if (
            not failed
            and state["history"]
            and inventory(root / state["history"][-1] / "model") == inventory(root / key / "model")
            and read(root / state["history"][-1] / "manifest.json") == manifest
        ):
            key = state["history"][-1]
        if not failed and state["history"][-1:] != [key]:
            state["history"].append(key)
            write(root / "state.json", state, replace=True)
        return dict(
            version=key,
            accepted=not failed,
            failed=failed,
            metrics=trial,
            baseline=baseline,
        )


def rollback(root):
    root = Path(root)
    with locked(root):
        state = read(root / "state.json")
        if len(state["history"]) < 2:
            raise ValueError("No previous model")
        key = state["history"][-2]
        previous = snapshot(root, key)
        if read(previous / "deployment.json")["failed"]:
            raise ValueError("Rejected rollback target")
        state["history"].pop()
        write(root / "state.json", state, replace=True)
        return dict(version=key)


def predict(root, a, *, require_interval=False):
    root = Path(root)
    key = read(root / "state.json")["history"][-1]
    current = snapshot(root, key)
    metadata = read(current / "deployment.json")
    if metadata["failed"]:
        raise ValueError("Rejected model")
    status = assess(
        a,
        metadata["profile"],
        verify(current / "model")["domain"],
        require_interval=require_interval,
    )
    if status["decision"] == "supported":
        with open_model(current / "model") as calc:
            energy, forces = evaluate(a, calc)
        status.update(energy_eV=energy, forces_eV_A=forces.tolist())
    return dict(version=key, **status)
