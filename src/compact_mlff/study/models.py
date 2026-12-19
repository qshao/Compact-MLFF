"""Train compact candidates and evaluate restored total energies and forces."""

import numpy as np

from compact_mlff.data.split import sha256

from .design import PairCalculator, fit
from .native import NativeCalculator, native_fit
from .storage import local_payload, read, write


def calculator(path, meta):
    if meta["family"] == "science":
        from ..science.potential import Potential

        return Potential(read(path, meta["sha256"]))
    if meta["family"] == "network":
        from .network import NetworkCalculator

        return NetworkCalculator(read(path, meta["sha256"]))
    if meta["family"] == "pair":
        return PairCalculator(read(path, meta["sha256"]))
    if sha256(path) != meta["sha256"]:
        raise ValueError("Model changed")
    return NativeCalculator(path, meta["family"], meta["offset"])


def train(folder, cfg, spec, training, labels, validation, target, method):
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "model.json"
    if not marker.exists():
        if spec["family"] == "network":
            from .network import train as fit_network

            path = folder / "potential.json"
            write(path, fit_network(training, labels, spec, cfg["seed"], cfg["cutoff"]))
            offset = 0.0
        elif spec["family"] == "pair":
            path = folder / "potential.json"
            species = sorted(set(training[0].atoms.numbers.tolist()))
            write(path, fit(training, labels, species, cfg["cutoff"], spec["width"]))
            offset = 0.0
        else:
            path, offset = native_fit(
                folder, cfg, spec, training, labels, validation, target, method
            )
        write(
            marker,
            dict(
                family=spec["family"],
                file=str(path.relative_to(folder)),
                sha256=sha256(path),
                offset=offset,
                bytes=path.stat().st_size,
            ),
        )
    meta = read(marker)
    path = local_payload(folder, meta["file"])
    if (
        sha256(path) != meta["sha256"]
        or path.stat().st_size != meta["bytes"]
        or meta["family"] != spec["family"]
    ):
        raise ValueError("Candidate model changed")
    return meta


def predict(calc, atoms):
    a = atoms.copy()
    for key in ("force", "forces"):
        a.arrays.pop(key, None)
    a.calc = calc
    e, f = a.get_potential_energy(), a.get_forces()
    if not np.isfinite(e) or not np.isfinite(f).all() or f.shape != (len(a), 3):
        raise ValueError("Nonfinite or invalid prediction")
    return float(e), f


def evaluate(calc, validation, target, thresholds):
    per_system = {}
    for frame in validation:
        e, f = predict(calc, frame.atoms)
        point = target[frame.id]
        de = 1000 * (e - point["energy"]) / len(f)
        df = 1000 * (f - point["forces"])
        row = per_system.setdefault(frame.system, dict(energies=[], forces=[]))
        row["energies"].append(de)
        row["forces"].extend(df.ravel().tolist())
    results = {}
    for key, row in per_system.items():
        stats = dict(
            energy_meV_atom=float(np.linalg.norm(row["energies"]) / np.sqrt(len(row["energies"]))),
            force_meV_A=float(np.linalg.norm(row["forces"]) / np.sqrt(len(row["forces"]))),
            worst_meV_A=float(np.max(np.abs(row["forces"]))),
        )
        results[key] = dict(stats, ratio=max(v / thresholds[k] for k, v in stats.items()))
    # Independent numerical check of the deployed energy/force convention.
    a = validation[0].atoms.copy()
    _, forces = predict(calc, a)
    i, k = np.unravel_index(np.argmax(abs(forces)), forces.shape)
    # Follow the platform's precision-specific displacements. Keep the absolute
    # 5 meV/A gate fixed and require agreement at two independent step sizes.
    steps = (
        (0.02, 0.01, 0.005) if getattr(calc, "single_precision", False) else (0.001, 0.0003, 0.0001)
    )
    errors = []
    for h in steps:
        minus, plus = a.copy(), a.copy()
        minus.positions[i, k] -= h
        plus.positions[i, k] += h
        derivative = (predict(calc, minus)[0] - predict(calc, plus)[0]) / (2 * h)
        errors.append(float(abs(forces[i, k] - derivative)))
    fd_error = float(np.median(errors))
    ratio = max(r["ratio"] for r in results.values())
    return dict(
        systems=results,
        worst_ratio=ratio,
        fd_error_eV_A=fd_error,
        fd_steps_A=list(steps),
        fd_errors_eV_A=errors,
        fd_component=[int(i), int(k)],
        passed=bool(ratio <= 1 and fd_error <= 0.005),
    )


def smallest(rows):
    eligible = [r for r in rows if r["passed"]]
    return min(
        eligible,
        key=lambda r: (
            -r.get("plugin_score", 0.0),
            r["profile"]["ms"]
            if r.get("profile", {}).get("objective") == "latency"
            else r["bytes"],
            r["bytes"],
            r["worst_ratio"],
            r["name"],
            r["iteration"],
        ),
        default=None,
    )


def eligible(history, policy):
    """A failed transfer audit invalidates earlier fits that depended on corrected labels."""
    threshold = policy.get("convergence", {}).get("coverage", 0.0)
    revoked = not history[-1].get("fidelity", {}).get("safe", True)
    rows = []
    for step in history:
        sources = step.get("fidelity", {}).get("sources", {})
        if revoked and any(
            v["reason"] == "corrected" and not v.get("excluded") for v in sources.values()
        ):
            continue
        if threshold and min(step["coverage"].values()) < threshold:
            continue
        rows.extend(step["models"])
    return smallest(rows)
