"""P1 paired thread sweep with immutable source inputs and per-case checkpoints."""

import csv
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from audit_qe import audit
from hybrid_v2.label256 import config
from salt_common import ROOT, lease, read, sha256, write

from compact_mlff_engines.periodic import qe

HERE = Path(__file__).resolve().parent
TRAIN = ROOT / "runs/hybrid_v2/train256"
OUT = ROOT / "runs/qe_acceleration/threads-001"
BUILD = ROOT / "runs/p7/gpu_engines_001"
BINARY = "5532a21d4cb64841215afdc44eaa414749967ddea506fbf887ceefaf0c9546ba"
CASES = (
    "nacl-7601-11800-original",
    "mgcl2-9201-13600-original",
    "nacl-7602-16800-original",
    "mgcl2-9202-14500-outer",
    "nacl-7603-18250-original",
    "mgcl2-9201-13600-outer",
    "nacl-7602-11700-original",
    "mgcl2-9202-14500-original",
)


def schedule():
    orders = ((2, 4, 8, 1), (4, 1, 2, 8), (1, 8, 4, 2), (8, 2, 1, 4))
    for rep in range(3):
        for i, key in enumerate(CASES):
            for threads in orders[(i // 2 + rep) % 4]:
                yield key, rep, threads


def sources():
    with (HERE / "baseline.csv").open() as f:
        records = {r["configuration"]: r for r in csv.DictReader(f)}
    if len(records) != 80:
        raise ValueError("Changed baseline")
    configs = {s: config(s) for s in ("nacl", "mgcl2")}
    data = {}
    for key in CASES:
        row = records[key]
        root = TRAIN / "qe" / key
        done = read(TRAIN / "done" / f"{key}.json")
        identity = read(root / "identity.json", done["identity"])
        result = read(root / "result.json", done["result"])
        attempt = row["attempt"]
        spec, cfg = configs[key.split("-")[0]]
        if (
            list(spec) != identity["spec"]
            or identity["binary"] != BINARY
            or sha256(cfg["executable"]) != BINARY
            or identity["image"] != cfg["image"]
            or identity["conv_thr"] != cfg.get("conv_thr", 1e-10)
            or identity["upfs"]
            != {s: sha256(p) for s, p in cfg["pseudopotentials"].items()}
            or sha256(root / attempt / "engine.log") != row["engine_log_sha256"]
        ):
            raise ValueError("Reference mismatch")
        inp = sha256(root / attempt / "pw.in")
        if inp != result["files"][attempt + "/pw.in"]:
            raise ValueError("Changed input")
        a = Atoms(
            numbers=identity["numbers"],
            positions=identity["positions"],
            cell=identity["cell"],
            pbc=True,
        )
        data[key] = (a, cfg, {"input": inp, "receipt": done, "baseline": row})
    return data


def delta(r, ref):
    err = np.array(r["forces"]) - np.array(ref["forces"])
    energy = 1000 * abs(r["energy"] - ref["energy"]) / len(err)
    rms = float(np.mean(err**2) ** 0.5)
    worst = float(np.linalg.norm(err, axis=1).max())
    return {
        "energy_meV_atom": energy,
        "force_rmse": rms,
        "max_vector": worst,
        "pass": energy <= 0.1 and rms <= 0.001 and worst <= 0.005,
    }


def measure(folder, source, threads):
    a, cfg, meta = source
    started = time.monotonic()
    attempt = folder / f"attempt-{time.time_ns()}"
    (attempt / "scratch").mkdir(parents=True)
    log = attempt / "engine.log"
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]

    def execute(cmd):
        if (
            sha256(attempt / "pw.in") != meta["input"]
            or cmd.count("OMP_NUM_THREADS=2") != 1
        ):
            raise ValueError("Changed QE input or thread control")
        cmd[cmd.index("OMP_NUM_THREADS=2")] = f"OMP_NUM_THREADS={threads}"
        name = "qe-p1-" + attempt.name
        cmd[2:2] = ["--name", name]
        with (
            log.open("w") as stdout,
            (attempt / "stderr.log").open("w") as stderr,
            (attempt / "gpu.csv").open("w") as gpu_log,
        ):
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    gpu,
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-l",
                    "5",
                ],
                stdout=gpu_log,
            )
            try:
                subprocess.run(
                    cmd, stdout=stdout, stderr=stderr, check=True, timeout=1800
                )
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "stop", name], check=False)
                raise
            finally:
                monitor.terminate()
                monitor.wait()
        return log.read_text()

    value = qe(a, attempt, cfg, execute)
    value.validate(a)
    text = log.read_text()
    if not re.search(r"running on\s+" + str(threads) + r"\s+processor core", text):
        raise ValueError("Unexpected OpenMP count")
    gpu_samples = np.loadtxt(attempt / "gpu.csv", delimiter=",", ndmin=2)
    timers = {
        k: float(t)
        for k, t in re.findall(
            r"^\s*(\w+)\s+:.*?CPU\s+([.\d]+)s WALL", text, re.MULTILINE
        )
    }
    rec = {
        "energy": value.energy_eV,
        "forces": value.forces_eV_per_A.tolist(),
        "threads": threads,
        "scf_iterations": int(
            re.search("convergence has been achieved in +([0-9]+)", text)[1]
        ),
        "seconds": {
            k: timers[k]
            for k in ("electrons", "c_bands", "PAW_pot", "sum_band", "forces")
        },
        "peak_sampled_MiB": float(gpu_samples[:, 0].max()),
        "files": {
            str(f.relative_to(folder)): sha256(f)
            for f in [
                log,
                attempt / "stderr.log",
                attempt / "pw.in",
                attempt / "gpu.csv",
            ]
        },
    }
    write(folder / "result.json", rec)
    write(folder / "audit.json", audit(folder))
    write(
        folder / "complete.json",
        {
            "seconds": time.monotonic() - started,
            "result": sha256(folder / "result.json"),
            "audit": sha256(folder / "audit.json"),
        },
    )


def run():
    data = sources()
    device = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "1",
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    write(
        OUT / "plan.json",
        {
            "device": device,
            "binary": BINARY,
            "threads_source": sha256(__file__),
            "build_flags": (BUILD / "qe76_compile.sh").read_text(),
            "compiler": (BUILD / "qe76_build.log").read_text().splitlines()[4],
            "allowed_cpus": sorted(os.sched_getaffinity(0)),
            "sources": {k: v[2] for k, v in data.items()},
            "order": list(schedule()),
        },
    )
    for key, rep, t in schedule():
        folder = OUT / key / str(rep) / str(t)
        if not (folder / "complete.json").exists():
            if (folder / "result.json").exists():
                raise ValueError(f"Check incomplete audit {folder}")
            with lease(1):
                print("Starting", key, rep, t, flush=True)
                measure(folder, data[key], t)
        done = read(folder / "complete.json")
        r = read(folder / "result.json", done["result"])
        read(folder / "audit.json", done["audit"])
        original = read(
            TRAIN / "qe" / key / "result.json", data[key][2]["receipt"]["result"]
        )
        check = delta(r, original)
        print("Finished", key, rep, t, round(done["seconds"], 2), check, flush=True)
        if not check["pass"]:
            raise ValueError("Failed historical parity")
    print("P1 complete", flush=True)


if __name__ == "__main__":
    run()
