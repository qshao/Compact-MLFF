"""Matched LAMMPS timing on a training geometry before finalist selection."""

from pathlib import Path

import numpy as np

from ..study.schema import fields, number
from .bridge import export_model
from .lammps import segment, tools


def preflight(policy):
    fields(policy, ["lmp", "plugin", "steps", "drift_meV_atom"])
    number(policy["steps"], "steps", True)
    number(policy["drift_meV_atom"], "drift_meV_atom")
    return tools(Path(policy["lmp"]), Path(policy["plugin"]))


def time_model(out, c, model, a, device):
    policy = c["auto"]["race"]
    if c["engines"] != preflight(policy):
        raise ValueError("Changed LAMMPS build")
    out.mkdir(parents=True, exist_ok=True)
    path = export_model(model, out / "candidate.cmlff")
    md = c["options"]
    result = segment(
        out / "matched",
        Path(policy["lmp"]),
        Path(policy["plugin"]),
        path,
        a,
        gpu=c["race_gpu"] if device == "cuda" else None,
        steps=policy["steps"],
        dt=md["dt_fs"],
        seed=37123,
        temperature=md["temperature_K"],
        blocks=3,
        warmup=10,
        resident=device == "cuda",
    )
    rates = result["steps_per_second"]
    return dict(
        rates=rates,
        median=result["median"],
        p95_ms=float(np.percentile(1000 / np.array(rates), 95)),
        drift_meV_atom=result["drift_meV_atom"],
        engine="LAMMPS",
        resident=device == "cuda",
    )
