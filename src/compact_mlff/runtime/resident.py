"""Qualify resident CUDA execution on the actual system and model."""

from pathlib import Path

import numpy as np
from ase.geometry import find_mic

from ..data.split import sha256
from ..study.storage import read, write

KERNELS = ("classic", "warp", "tiled", "paired", "half")


def choose(rows, candidates=KERNELS):
    """Compare only numerically qualified kernels with the classic reference."""
    if [r["kernel"] for r in rows] != list(candidates):
        raise ValueError("Missing or reordered resident probes")
    best = rows[0]
    if any(best[k] != 0 for k in ("position_A", "velocity_delta", "drift_delta")):
        raise ValueError("Invalid classic reference")
    for row in rows:
        rates = row["rates"]
        if (
            len(rates) != 3
            or not np.isfinite(rates).all()
            or min(rates) <= 0
            or row["median"] != float(np.median(rates))
        ):
            raise ValueError("Invalid resident rates")
        if (
            0 <= row["position_A"] < 1e-7
            and 0 <= row["velocity_delta"] < 1e-6
            and 0 <= row["drift_delta"] < 1e-6
            and row["median"] > 1.03 * rows[0]["median"]
            and row["median"] > best["median"]
        ):
            best = row
    return best["kernel"]


def probe(out, exe, plugin, model, atoms, args):
    """Use identical initial velocities and timings, with no production steps."""
    from . import lammps

    rows = []
    for kernel in KERNELS:
        folder = out / ("kernel-" + kernel)
        trial = dict(
            args, resident_kernel=kernel, ensemble="NVE", steps=50, blocks=3, warmup=20
        )
        r = lammps.segment(folder, exe, plugin, model, atoms, **trial)
        x = lammps.endpoint(folder, atoms)
        if not rows:
            ref = x
            drift = r["drift_meV_atom"]
        rows.append(
            dict(
                kernel=kernel,
                rates=r["steps_per_second"],
                median=r["median"],
                position_A=float(
                    find_mic(x.positions - ref.positions, x.cell, pbc=True)[1].max()
                ),
                velocity_delta=float(
                    np.max(abs(x.get_velocities() - ref.get_velocities()))
                ),
                drift_delta=abs(r["drift_meV_atom"] - drift),
            )
        )
    selected = choose(rows)
    write(out / "resident.json", dict(rows=rows, selected=selected))
    return selected


def verify(out, protocol):
    evidence = read(Path(out) / "resident.json")
    candidates = tuple(protocol.get("resident_candidates", KERNELS[:4]))
    if candidates not in (KERNELS[:4], KERNELS):
        raise ValueError("Unknown resident candidate list")
    selected = choose(evidence["rows"], candidates)
    if evidence["selected"] != selected:
        raise ValueError("Inconsistent resident kernel selection")
    for row in evidence["rows"]:
        segment = read(Path(out) / ("kernel-" + row["kernel"]) / "segment.json")
        key = segment["key"]
        if (
            key.get("resident_kernel", "classic") != row["kernel"]
            or not key["resident"]
            or key["ensemble"] != "NVE"
            or key["mixed"]
            or row["rates"] != segment["steps_per_second"]
        ):
            raise ValueError("Inconsistent resident benchmark")
        comparable = {k: v for k, v in key.items() if k != "resident_kernel"}
        if row["kernel"] == "classic":
            baseline = comparable
            if (
                key["model"] != sha256(Path(out) / "initial.cmlff")
                or key["binary"] != protocol["tools"]
                or key["gpu"] != protocol["gpu"]
                or key["previous"] is not None
                or (key["steps"], key["warmup"], key["blocks"]) != (50, 20, 3)
            ):
                raise ValueError("Wrong resident reference")
            drift = segment["drift_meV_atom"]
        if row["drift_delta"] != abs(segment["drift_meV_atom"] - drift):
            raise ValueError("Inconsistent resident drift")
        if comparable != baseline:
            raise ValueError("Unmatched resident probes")
    return selected
