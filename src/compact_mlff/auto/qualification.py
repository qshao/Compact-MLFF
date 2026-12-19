"""Verify the chain of custody before handing a model to a deployment operator."""

from pathlib import Path
import shutil
from ..data.split import sha256
from ..study.storage import verify, read, write, inventory
from ..study.evidence import verify as verify_evaluation
from .workflow import verify_auto


def qualify(run, confirmation, out):
    run, confirmation, out = map(Path, (run, confirmation, out))
    if out.exists() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (run, confirmation)
    ):
        raise ValueError("Use a fresh external destination")
    selected = verify_auto(run)
    external = verify_evaluation(confirmation)
    if not selected["winner"] or "model" not in external:
        raise ValueError("A locked development winner and confirmation are required")
    evidence = read(confirmation / "comparison.json")
    if external["model"] != selected["winner"]["sha256"] or evidence["study"] != sha256(
        run / "CONTENTS.json"
    ):
        raise ValueError("Confirmation belongs to another model or study")
    protocol = read(run / "protocol.json")
    cfg = protocol["policy"]
    criteria = protocol["auto"].get("qualification", {})
    failures = []
    groups = {row["group"] for row in read(confirmation / "predictions.json")}
    if external["status"] != "MET_LIMITS" or set(external["systems"]) != set(
        cfg["systems"]
    ):
        failures.append("independent_limits")
    for system, stats in external["systems"].items():
        if any(
            stats[k] > cfg["accuracy"][k]
            for k in ("energy_meV_atom", "force_meV_A", "worst_meV_A")
        ):
            failures.append(system)
    if len(groups) < criteria.get("min_groups", 2):
        failures.append("independent_groups")
    if groups & set(protocol["roles"].values()):
        failures.append("overlap")
    checks = read(run / "application.json")["result"]
    if not set(criteria.get("require_checks", [])) <= set(checks):
        failures.append("missing_checks")
    if protocol["options"]["steps"] * protocol["options"]["dt_fs"] < criteria.get(
        "min_md_fs", 10000
    ):
        failures.append("short_dynamics")
    if not criteria:
        failures.append("no_predeclared_deployment_policy")
    result = dict(
        status="WITHHELD" if failures else "PASSED_DECLARED_CHECKS",
        scope="specified hardware, composition and checks only",
        failed=failures,
        model=external["model"],
        confirmation=sha256(confirmation / "CONTENTS.json"),
        study=evidence["study"],
        independent_groups=len(groups),
        hardware=protocol["hardware"],
        criteria=criteria,
        application_validated=False,
    )
    out.mkdir(parents=True)
    if not failures:
        shutil.copytree(run / "model", out / "model")
        if verify(out / "model")["model"]["sha256"] != external["model"]:
            raise ValueError("Changed deployment payload")
    write(out / "qualification.json", result)
    write(out / "CONTENTS.json", inventory(out))
    return result
