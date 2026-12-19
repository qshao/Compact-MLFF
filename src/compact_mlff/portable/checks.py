"""Matched development checks. Every built-in metric is smaller-is-better."""

import numpy as np
from ase import units
from ase.geometry import minkowski_reduce
from ase.md.verlet import VelocityVerlet

from .adapters import resolve


def evaluate(a, calc):
    b = a.copy()
    b.calc = calc
    e = b.get_potential_energy()
    f = b.get_forces()
    if not np.isfinite(e) or f.shape != (len(b), 3) or not np.isfinite(f).all():
        raise ValueError("Invalid model output")
    return e, f


def dynamics(a, calc, spec, rdf):
    steps = spec["steps"]
    if (
        spec["ensemble"] != "NVE"
        or type(steps) != int
        or steps < 1
        or not 0 < spec["dt_fs"] < np.inf
        or not 0 < spec["temperature_K"] < np.inf
    ):
        raise ValueError("Specify NVE steps, temperature and timestep")
    b = a.copy()
    b.calc = calc
    mass = b.get_masses()[:, None]
    v = np.random.default_rng(spec["seed"]).normal(size=(len(a), 3)) / np.sqrt(mass)
    v -= np.average(v, axis=0, weights=mass[:, 0])
    b.set_velocities(
        v
        * np.sqrt(
            (3 * len(a) - 3) * units.kB * spec["temperature_K"] / np.sum(mass * v * v)
        )
    )
    md = VelocityVerlet(b, spec["dt_fs"] * units.fs)
    e = b.get_total_energy()
    drift = 0.0
    if rdf:
        edges = np.asarray(spec["edges_A"])
        if (
            not a.pbc.all()
            or len(edges) < 2
            or edges[0] < 0
            or not (np.diff(edges) > 0).all()
            or edges[-1] > min(np.linalg.norm(minkowski_reduce(a.cell)[0], axis=1)) / 2
        ):
            raise ValueError(
                "Use periodic RDF bins within half the shortest lattice translation"
            )
        counts = np.zeros(len(edges) - 1)
    for _ in range(steps):
        md.run(1)
        delta = abs(b.get_total_energy() - e) / len(a)
        if not np.isfinite(delta):
            raise ValueError("Unstable dynamics")
        drift = max(drift, delta)
        if rdf:
            distances = b.get_all_distances(mic=True)[np.triu_indices(len(a), 1)]
            counts += np.histogram(distances, edges)[0]
    if not rdf:
        return drift
    observed = (
        counts
        * b.get_volume()
        / (steps * len(distances) * 4 * np.pi / 3 * np.diff(edges**3))
    )
    ref, err = np.asarray(spec["reference"]), np.asarray(spec["uncertainty"])
    if ref.shape != observed.shape or err.shape != ref.shape or not (err > 0).all():
        raise ValueError("Specify reference RDF and positive uncertainty per bin")
    return np.max(abs(observed - ref) / err)


def measure(kind, spec, cases, calc, pred):
    if kind == "force_rmse":
        return np.sqrt(
            np.mean(
                np.concatenate(
                    [
                        (f - a.get_forces()) ** 2
                        for a, (_, f) in zip(cases, pred, strict=True)
                    ]
                )
            )
        )
    if kind == "energy_rmse":
        return np.sqrt(
            np.mean(
                [
                    ((e - a.get_potential_energy()) / len(a)) ** 2
                    for a, (e, _) in zip(cases, pred, strict=True)
                ]
            )
        )
    if kind in ("dimer", "strain"):
        a = cases[0]
        if len(cases) < 2 or any(
            b.get_chemical_symbols() != a.get_chemical_symbols() for b in cases
        ):
            raise ValueError("Supply an ordered curve with matching atom identities")
        if kind == "strain":
            if not all(
                b.pbc.all()
                and np.allclose(
                    a.get_scaled_positions(wrap=False),
                    b.get_scaled_positions(wrap=False),
                )
                for b in cases
            ) or all(np.allclose(a.cell, b.cell) for b in cases):
                raise ValueError("Use homogeneously strained cells")
        elif any(len(b) != 2 or b.pbc.any() for b in cases):
            raise ValueError("Use isolated two-atom dimers")
        errors = np.array(
            [
                e - b.get_potential_energy()
                for b, (e, _) in zip(cases, pred, strict=True)
            ]
        )
        return np.max(abs(errors - errors[0]))
    if kind == "contact":
        peaks = []
        for a in cases:
            b = a.copy()
            i, j = spec["pair"]
            if not 0.35 <= spec["distance_A"] < a.get_distance(i, j, mic=True):
                raise ValueError("Specify shorter safe contact distance")
            b.set_distance(i, j, spec["distance_A"], mic=True)
            _, f = evaluate(b, calc)
            if np.dot(f[j] - f[i], b.get_distance(i, j, mic=True, vector=True)) <= 0:
                raise ValueError("Attractive or flat close contact")
            peaks.append(np.linalg.norm(f, axis=1).max())
        return max(peaks)
    if kind in ("drift", "rdf"):
        return max(dynamics(a, calc, spec, kind == "rdf") for a in cases)
    if kind == "adapter":
        return resolve("check", spec["adapter"])[0](
            cases, calc, spec.get("options", {})
        )
    raise ValueError(f"Unknown application check {kind}")


def validate(calc, cases, checks):
    if not cases or any(a.info.get("role") != "valid" for a in cases):
        raise ValueError("Supply development validation only")
    if not checks or "force_rmse" not in checks:
        raise ValueError("Require force_rmse baseline")
    pred = [evaluate(a, calc) for a in cases]
    result = {}
    for name, spec in checks.items():
        kind = spec.get("kind", name)
        if name == "force_rmse" and kind != name:
            raise ValueError("Keep force baseline")
        ids = spec.get("indices", list(range(len(cases))))
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(type(k) != int or not 0 <= k < len(cases) for k in ids)
            or (name == "force_rmse" and len(ids) != len(cases))
        ):
            raise ValueError("Invalid application subset")
        value = float(
            measure(kind, spec, [cases[k] for k in ids], calc, [pred[k] for k in ids])
        )
        if not 0 <= value < np.inf or not 0 <= spec["limit"] < np.inf:
            raise ValueError("Expected finite nonnegative error and limit")
        result[name] = dict(value=value, passed=value <= spec["limit"])
        if kind == "adapter":
            result[name]["plugin"] = resolve("check", spec["adapter"])[1]
    return result
