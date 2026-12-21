"""Verified single-GPU QE calculations. Every attempt has fresh scratch."""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from ase.io import read as read_atoms
from compact_mlff_engines.periodic import qe

from salt_common import OUT, ROOT, crystal, deadline, lease, read, sha256, start, write

UPF = {
    "Na": (
        "Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
        "2ef613181778bf298af56327b0ac4ee4c85a8714d7c2967cb3e7e250e3a3404f",
    ),
    "Cl": (
        "Cl.pbe-n-kjpaw_psl.1.0.0.UPF",
        "74008956dde5d235330a1561c180273fc78996eed51dca09039362f89a0988ab",
    ),
}
BASE = (68, 480, 1)
HIGH = (85, 600, 1)


def recipe(spec):
    cfg = yaml.safe_load((ROOT / "configs/gpu_engines.yaml").read_text())["qe"]
    cfg["executable"] = str(ROOT / cfg["executable"])
    cfg["pseudopotentials"] = {}
    for sym, (name, digest) in UPF.items():
        p = OUT / "pseudo" / name
        if sha256(p) != digest:
            raise ValueError("Changed UPF")
        cfg["pseudopotentials"][sym] = str(p)
    cfg.update(
        ecutwfc=spec[0], ecutrho=spec[1], kpts=[spec[2]] * 3, gamma_only=spec[2] == 1
    )
    return cfg


def point(
    a, folder, spec, startup=False, *, profile=None, timeout=None, cached_only=False
):
    cfg = recipe(spec) if profile is None else profile
    if (cfg["ecutwfc"], cfg["ecutrho"], cfg["kpts"], cfg["gamma_only"]) != (
        spec[0],
        spec[1],
        [spec[2]] * 3,
        spec[2] == 1,
    ):
        raise ValueError("Inconsistent recipe")
    identity = {
        "numbers": a.numbers.tolist(),
        "positions": a.positions.tolist(),
        "cell": a.cell.array.tolist(),
        "spec": list(spec),
        "image": cfg["image"],
        "binary": sha256(cfg["executable"]),
        "upfs": {k: sha256(Path(v)) for k, v in cfg["pseudopotentials"].items()},
        "startup": startup,
    }
    if profile is not None:
        identity["conv_thr"] = cfg.get("conv_thr", 1e-10)
    write(folder / "identity.json", identity)
    receipt = folder / "result.json"
    if receipt.exists():
        result = read(receipt)
        for key, digest in result["files"].items():
            if sha256(folder / key) != digest:
                raise ValueError("Changed reference")
        return result
    if cached_only:
        raise FileNotFoundError(receipt)
    attempt = folder / f"attempt-{time.time_ns()}"
    attempt.mkdir()
    (attempt / "scratch").mkdir()
    begin = time.time()

    def run(cmd):
        log = attempt / "engine.log"
        name = f"ms1-{attempt.name}"
        cmd[2:2] = ["--name", name]
        with log.open("w") as fp, (attempt / "stderr.log").open("w") as err:
            try:
                subprocess.run(
                    cmd,
                    stdout=fp,
                    stderr=err,
                    check=True,
                    timeout=timeout
                    if timeout is not None
                    else max(1, min(5400, deadline() - time.time())),
                )
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "stop", name], check=False)
                raise
        return log.read_text()

    result = qe(a, attempt, cfg, run, startup)
    rec = {
        "elapsed": time.time() - begin,
        "files": {
            str(p.relative_to(folder)): sha256(p)
            for p in (attempt / "engine.log", attempt / "pw.in", attempt / "stderr.log")
        },
    }
    if startup:
        rec.update(result)
    else:
        result.validate(a)
        frame = read_atoms(attempt / "engine.log", format="espresso-out")
        np.testing.assert_allclose(frame.cell.array, a.cell.array, atol=2e-5, rtol=0)
        np.testing.assert_allclose(frame.positions, a.positions, atol=2e-5, rtol=0)
        rec.update(
            energy=result.energy_eV,
            forces=result.forces_eV_per_A.tolist(),
            **result.diagnostics,
        )
    write(receipt, rec)
    print(folder.name, spec, rec["elapsed"], flush=True)
    return rec


if __name__ == "__main__":
    start()
    with lease(int(sys.argv[1])):
        print(point(crystal(), OUT / "startup", BASE, True))
