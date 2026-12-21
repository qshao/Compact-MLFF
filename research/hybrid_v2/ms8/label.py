"""Two restartable workers for the frozen prospective MS8 campaign."""

import os
import sys
import time

import numpy as np
from ase.io import read as read_xyz
from audit_qe import audit
from campaign import claim
from qe_acceleration.solver_inputs import BINARY, OUT, render
from qe_acceleration.solver_run import launch
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write
from compact_mlff_engines.periodic import qe

from ..label256 import config
from . import plan
from .sample import BASE, SEEDS

SETTING = "david4+minimal"


def recipe(name):
    report = OUT / "confirmation/report.json"
    score = read(report)["summary"][name][SETTING]
    if score["accepted"] != 6 or not score["eligible"] or not score["storage_eligible"]:
        raise ValueError("No confirmed recipe")
    spec, cfg = config(name)
    if sha256(cfg["executable"]) != BINARY:
        raise ValueError("Unexpected QE binary")
    write(
        BASE / f"{name}-qe.json",
        {
            "spec": list(spec),
            "binary": BINARY,
            "profile": cfg,
            "pseudos": {s: sha256(p) for s, p in cfg["pseudopotentials"].items()},
            "setting": SETTING,
            "evidence": sha256(report),
            "code": sha256(__file__),
        },
    )
    return cfg


def run_one(gpu, name, row, cfg):
    key = row["id"]
    folder = BASE / "qe" / key
    a = plan.atoms(row)
    write(
        folder / "identity.json",
        {"row": row, "recipe": sha256(BASE / f"{name}-qe.json")},
    )
    receipt = folder / "result.json"
    if not receipt.exists():
        path = folder / f"attempt-{time.time_ns()}"
        (path / "scratch").mkdir(parents=True)

        def execute(cmd):
            pw = path / "pw.in"
            pw.write_text(render(pw.read_text(), SETTING))
            return launch(cmd, path)

        print("Running", gpu, key, flush=True)
        start = time.monotonic()
        value = qe(a, path, cfg, execute)
        value.validate(a)
        frame = read_xyz(path / "engine.log", format="espresso-out")
        np.testing.assert_allclose(frame.cell.array, a.cell.array, rtol=0, atol=2e-5)
        np.testing.assert_allclose(frame.positions, a.positions, rtol=0, atol=2e-5)
        xml = path / "scratch/pwscf.save/data-file-schema.xml"
        write(
            receipt,
            {
                "energy": value.energy_eV,
                "forces": value.forces_eV_per_A.tolist(),
                "seconds": time.monotonic() - start,
                "gpu": gpu,
                "files": {
                    str(p.relative_to(folder)): sha256(p)
                    for p in [
                        path / "engine.log",
                        path / "pw.in",
                        path / "stderr.log",
                        xml,
                    ]
                },
                **value.diagnostics,
            },
        )
    r = read(receipt)
    if any(sha256(folder / p) != digest for p, digest in r["files"].items()):
        raise ValueError("QE outputs changed")
    write(folder / "audit.json", audit(folder))
    write(
        BASE / "done" / f"{key}.json",
        {
            "result": sha256(receipt),
            "identity": sha256(folder / "identity.json"),
            "audit": sha256(folder / "audit.json"),
            "seconds": r["seconds"],
            "attempts": len(list(folder.glob("attempt-*"))),
        },
    )
    print("Accepted", key, r["seconds"], flush=True)


def inputs(name, stage):
    p = BASE / f"{name}-{stage}.json"
    if stage == "evaluation" and not p.exists():
        if not (BASE / f"{name}-sampled.json").exists():
            return []
        with claim(BASE / f"{name}-plan.lock") as owner:
            if not owner:
                return []
            if not p.exists():
                plan.freeze(name, stage)
    data = read(p)
    if data["code"] != sha256(plan.__file__):
        raise ValueError("Changed sampling plan")
    write(BASE / "frozen" / p.name, {"digest": sha256(p)})
    return data["rows"]


def run(gpu, check=False):
    configs = {name: recipe(name) for name in SEEDS}
    training = {s: inputs(s, "training") for s in SEEDS}
    if check:
        print("Verified recipes and training plans", flush=True)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise ValueError("Unexpected GPU")
    while True:
        jobs = []
        for stage in ("training", "evaluation"):
            sets = [
                training[s] if stage == "training" else inputs(s, stage) for s in SEEDS
            ]
            for i in range(max(map(len, sets))):
                for j in (gpu, 1 - gpu):
                    if i < len(sets[j]):
                        jobs.append((list(SEEDS)[j], sets[j][i]))
        pending = [
            (s, r)
            for s, r in jobs
            if not (BASE / "done" / (r["id"] + ".json")).exists()
        ]
        if not pending and len(jobs) == 56:
            print("All 56 jobs completed", flush=True)
            return
        if not pending:
            time.sleep(45)
            continue
        with lease(gpu):
            for name, row in pending:
                key = row["id"]
                with claim(BASE / "locks" / key) as owner:
                    if owner and not (BASE / "done" / f"{key}.json").exists():
                        run_one(gpu, name, row, configs[name])
                        break
            else:
                time.sleep(15)


if __name__ == "__main__":
    run(int(sys.argv[1]), "--check" in sys.argv)
