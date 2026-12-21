"""Copy a compact immutable evidence set locally. Exclude pseudopotentials and scratch."""

import shutil
import sys
from pathlib import Path

from compact_mlff.study.storage import inventory, read, sha256, write

from . import observables, replay
from .plan import OUT, SEEDS


def gather(tag):
    files = [
        "training.json",
        "evaluation.json",
        "fits/results.json",
        "fits/plan.json",
        "freeze.json",
        "checks.json",
        "nve.json",
        "nve-state.json",
        "mesh-resolution.json",
        "cpu-parity.json",
        "attribution.json",
        "grid.json",
        "geometry.json",
        "features.json",
        "predicted.json",
        "predictions/identity.json",
        "independent.json",
        f"gpucheck/{tag}/results.json",
        f"precision/{tag}/plan.json",
        f"precision/{tag}/results.json",
        f"coarse/{tag}/plan.json",
        f"coarse/{tag}/results.json",
        f"coarse/{tag}/numerics.json",
        f"extended/{tag}/result.json",
        f"extended/{tag}/handoff.json",
        f"extended/{tag}/initial.json",
        f"extended/{tag}/initial-state.json",
        f"native/{read(OUT / 'native' / tag / 'identity.json')['cpp']}/build.json",
        "supplement.json",
        f"scaling/{tag}/2000steps/audit.json",
        f"native/{tag}/benchmark.json",
        f"native/{tag}/identity.json",
        "liquid/protocol.json",
        "liquid/relocation-cancelled.json",
        "liquid/summary.json",
    ]
    for stage in ("training", "evaluation"):
        rows, _ = observables.labels(stage)
        for name in ("labels", "analysis", "identity"):
            files.append(f"{stage}/{name}.json")
        for name in ("identity", "complete"):
            files.append(f"paths/{stage}/{name}.json")
        for row in rows:
            key = row["id"]
            files.extend([f"{stage}/done/{key}.json", f"{stage}/qe/{key}/audit.json"])
    for seed in SEEDS:
        files.extend(
            [f"independent/{seed}.json", f"independent/md/mgcl2/{seed}/screen.json"]
        )
    for k in read(OUT / "freeze.json")["models"]:
        files.extend([f"fits/{k}/{v}.json" for v in range(5)])
        files.extend([f"fits/{k}/oof.json", f"predictions/{k}.json"])
    for pattern in (
        "convergence/*.json",
        "liquid/*/*/result.json",
        "liquid/input*.json",
        "liquid/input*.data",
        f"native/{tag}/*.json",
        f"native/{tag}/*/result.json",
        f"scaling/{tag}/2000steps/hybrid/*/input.data",
        f"scaling/{tag}/2000steps/*/*/result.json",
    ):
        files.extend(str(s.relative_to(OUT)) for s in OUT.glob(pattern))
    return sorted(set(files))


def run(tag):
    root = Path(__file__).parent
    target = root / "evidence"
    for name in gather(tag):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if sha256(dest) != sha256(OUT / name):
                raise ValueError(f"Changed evidence {dest}")
        else:
            shutil.copyfile(OUT / name, dest)
    files = inventory(target)
    files.pop("manifest.json", None)
    sources = {
        s.name: sha256(s)
        for s in root.iterdir()
        if s.suffix in (".py", ".sh", ".cpp", ".in")
        or s.name in ("DIAGNOSTICS.md", "PROTOCOL.md", "LIQUID.md", "MPA32.md")
    }
    sources["sidecar/native_mpa.py"] = sha256(root / "sidecar/native_mpa.py")
    write(
        target / "manifest.json",
        {
            "files": files,
            "sources": sources,
            "scope": "MgCl2 local research. Evaluation records excluded from fitting and selection.",
            "tag": tag,
        },
    )
    replay.run(target)


if __name__ == "__main__":
    run(sys.argv[1])
