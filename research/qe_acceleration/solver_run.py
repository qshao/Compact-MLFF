"""One isolated QE solver trial. The frozen P1 code and training tree stay read-only."""

import os
import re
import subprocess
import time

import numpy as np
from audit_qe import audit
from compact_mlff_engines.periodic import qe
from salt_common import lease

from .solver_inputs import OUT, render
from .threads import TRAIN, delta, read, sha256, write


def launch(cmd, path):
    if (
        cmd.count("OMP_NUM_THREADS=2") != 1
        or "device=" + os.environ["CUDA_VISIBLE_DEVICES"] not in cmd
    ):
        raise ValueError("Unexpected resources")
    name = "solver-" + path.name
    cmd[2:2] = ["--name", name]
    with (
        (path / "engine.log").open("w") as stdout,
        (path / "stderr.log").open("w") as stderr,
        (path / "memory.csv").open("w") as mem,
    ):
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                os.environ["CUDA_VISIBLE_DEVICES"],
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-l",
                "5",
            ],
            stdout=mem,
        )
        try:
            subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=1800, check=True)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "stop", name], check=False)
            raise
        finally:
            monitor.terminate()
            monitor.wait()
    return (path / "engine.log").read_text()


def scratch_sizes(path):
    sizes = [
        (f.name, f.stat().st_size)
        for f in path.rglob("*")
        if f.is_file() and not f.is_symlink()
    ]
    return {
        "scratch_bytes": sum(n for _, n in sizes),
        "wfc_bytes": sum(n for name, n in sizes if name.startswith("wfc")),
    }


def measure(folder, source, arm):
    a, cfg, meta = source
    path = folder / f"attempt-{time.time_ns()}"
    (path / "scratch").mkdir(parents=True)
    pw = path / "pw.in"

    def execute(cmd):
        if sha256(pw) != meta["input"]:
            raise ValueError("Changed input")
        pw.write_text(render(pw.read_text(), arm))
        return launch(cmd, path)

    started = time.monotonic()
    try:
        value = qe(a, path, cfg, execute)
    except (
        subprocess.TimeoutExpired,
        subprocess.CalledProcessError,
        ValueError,
    ) as exc:
        if arm == "control" or not (path / "engine.log").exists():
            raise
        log = (path / "engine.log").read_text()
        if (
            not isinstance(exc, subprocess.TimeoutExpired)
            and "Program PWSCF" not in log
        ):
            raise
        write(
            folder / "failure.json",
            {
                "arm": arm,
                "reason": str(exc),
                "seconds": time.monotonic() - started,
                "log": str(path.name),
                "sha256": sha256(path / "engine.log"),
            },
        )
        return
    value.validate(a)
    text = (path / "engine.log").read_text()
    if not re.search(r"running on\s+2 processor cores", text):
        raise ValueError("Thread mismatch")
    timers = {
        k: float(t)
        for k, t in re.findall(
            r"^\s*(\w+)\s+:.*?CPU\s+([.\d]+)s WALL", text, re.MULTILINE
        )
    }
    result = {
        "arm": arm,
        **scratch_sizes(path / "scratch"),
        "energy": value.energy_eV,
        "forces": value.forces_eV_per_A.tolist(),
        "iterations": int(
            re.search("convergence has been achieved in +([0-9]+)", text)[1]
        ),
        "memory": float(
            np.loadtxt(path / "memory.csv", delimiter=",", ndmin=2)[:, 0].max()
        ),
        "timers": {
            k: timers.get(k)
            for k in (
                "electrons",
                "c_bands",
                "h_psi",
                "vloc_psi",
                "fft",
                "ffts",
                "fftw",
                "mix_rho",
                "rdiaghg",
                "PAW_pot",
                "sum_band",
                "forces",
            )
        },
        "files": {
            str(f.relative_to(folder)): sha256(f) for f in path.iterdir() if f.is_file()
        },
    }
    write(folder / "result.json", result)
    write(folder / "audit.json", audit(folder))
    write(
        folder / "complete.json",
        {
            "seconds": time.monotonic() - started,
            "receipt": sha256(folder / "result.json"),
            "audit": sha256(folder / "audit.json"),
        },
    )


def trial(data, phase, key, rep, arm):
    folder = OUT / phase / key / str(rep) / arm
    done = folder / "complete.json"
    failed = folder / "failure.json"
    if not done.exists() and not failed.exists():
        if (folder / "result.json").exists():
            raise ValueError(f"Check interrupted audit {folder}")
        with lease(1):
            print("Running", phase, key, rep, arm, flush=True)
            measure(folder, data[key], arm)
    if failed.exists():
        failure = read(failed)
        if sha256(folder / failure["log"] / "engine.log") != failure["sha256"]:
            raise ValueError("Changed failure record")
        return None
    rec = read(done)
    r = read(folder / "result.json", rec["receipt"])
    read(folder / "audit.json", rec["audit"])
    if arm != r["arm"] or any(sha256(folder / k) != v for k, v in r["files"].items()):
        raise ValueError("Changed result")
    ref = read(TRAIN / "qe" / key / "result.json", data[key][2]["receipt"]["result"])
    check = delta(r, ref)
    if not check["pass"] and arm == "control":
        raise ValueError("Control failed historical parity")
    return {
        **r,
        "elapsed": rec["seconds"],
        "historical": check,
        "attempts": len(list(folder.glob("attempt-*"))),
    }
