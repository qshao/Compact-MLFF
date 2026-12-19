"""Submit persistent single-GPU studies and record the service receipt."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

from .inputs import load_inputs
from .storage import read


def submit(args):
    from compact_mlff.project import project_root
    from compact_mlff.resources import gpu_inventory

    root = project_root()
    if args.action == "project":
        from ..portfolio.workflow import recipe

        cfg, _, plan = load_inputs(recipe(args.config)["study"], check_engines=False)
    elif args.action == "campaign":
        from ..runtime.campaign import config

        cfg, _, plan = load_inputs(config(args.config)["study"], check_engines=False)
    else:
        cfg, _, plan = load_inputs(args.config)
    if (
        args.action not in ("auto", "runtime", "cupotential", "campaign", "project")
        and not plan["gpu"]
    ):
        raise ValueError("Use study run for a CPU study")
    if args.gpu not in {r["index"] for r in gpu_inventory()}:
        raise ValueError("GPU unavailable")
    busy = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if busy.strip():
        raise ValueError("GPU in use")
    out = args.output.resolve()
    if out.exists() != args.resume:
        raise ValueError("Use a fresh directory, or --resume for an interrupted run")
    name = "compact-study-" + uuid.uuid4().hex[:12]
    log = out.parent / (name + ".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "systemd-run",
        "--user",
        "--unit=" + name,
        "--property=Type=exec",
        "--property=RemainAfterExit=yes",
        "--property=RuntimeMaxSec=infinity",
        "--property=Restart=no",
        "--property=StandardError=inherit",
        "--property=StandardOutput=append:" + str(log),
        "--working-directory=" + str(root),
        "--setenv=PYTHONPATH=" + str(Path(__file__).resolve().parents[2]),
        "--setenv=COMPACT_MLFF_ROOT=" + str(root),
        "--setenv=CUDA_VISIBLE_DEVICES=" + str(args.gpu),
        "--setenv=OMP_NUM_THREADS=2",
        "--setenv=OPENBLAS_NUM_THREADS=1",
        sys.executable,
        "-u",
        "-m",
        "compact_mlff.cli",
        "study",
        args.action + "-worker"
        if args.action in ("auto", "runtime", "cupotential", "campaign", "project")
        else "worker",
        str(args.config.resolve()),
        str(out),
        "--gpu",
        str(args.gpu),
    ]
    if args.action in ("auto", "project") and os.environ.get("COMPACTOPS_LIBRARY"):
        path = Path(os.environ["COMPACTOPS_LIBRARY"]).resolve(strict=True)
        cmd.insert(
            cmd.index(sys.executable), "--setenv=COMPACTOPS_LIBRARY=" + str(path)
        )
    if args.action == "auto":
        if args.policy and read(args.policy).get("native_threads"):
            from ..runtime.search import library

            cmd.insert(
                cmd.index(sys.executable), "--setenv=CMLFF_LIBRARY=" + str(library())
            )
        for key in ("policy", "database"):
            value = getattr(args, key)
            if value is not None:
                cmd.extend(["--" + key, str(value.resolve())])
    if args.action == "cupotential":
        cmd.extend(
            [
                "--study",
                str(args.study.resolve()),
                "--python",
                str(args.python.absolute()),
                "--replicate",
                str(args.replicate),
            ]
        )
    if args.action == "runtime":
        cmd.extend(
            [
                "--study",
                str(args.study.resolve()),
                "--library",
                str(args.library.resolve()),
                "--steps",
                str(args.steps),
                "--blocks",
                str(args.blocks),
                "--repeats",
                str(args.repeats),
                "--threads",
                *map(str, args.threads),
            ]
        )
    if args.resume:
        cmd.append("--resume")
    subprocess.run(cmd, check=True)
    receipt = subprocess.check_output(
        [
            "systemctl",
            "--user",
            "show",
            name,
            "-p",
            "SubState",
            "-p",
            "MainPID",
            "-p",
            "ExecStart",
        ],
        text=True,
    )
    log.with_suffix(".submission").write_text(receipt)
    return dict(service=name, log=str(log), output=str(out), scope=cfg["scope"])
