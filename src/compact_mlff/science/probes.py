"""Numerical checks, label-free extrapolation probes and short application pilots."""

import numpy as np
from ase import units
from ase.md.verlet import VelocityVerlet
from ..evaluation.numerical import numerical_checks
from ..evaluation.stress import stress_consistency
from ..evaluation.rdf import radial_distribution
from ..evaluation.md_stability import drift_uncertainty
from ..physics.water import infer_molecules, validate_molecules
from ..portable.checks import evaluate
from ..study.chemistry import geometry_key
from ..study.design import radial
from ..uncertainty.selection import _perturb, _safe, _water_groups
from .potential import Potential
from .grouped import metrics


def physics(spec, valid, seed):
    calc = Potential(spec)
    a = valid[0].atoms
    periodic = spec["periodic"]
    results = {}
    if periodic:
        check = numerical_checks(a, calc, seed=seed)
        check.pop("stress")
        results["symmetry"] = check
        results["stress"] = stress_consistency(a, calc)
    else:
        e, f = evaluate(a, calc)
        b = a.copy()
        b.translate([0.5, 0.1, 0.2])
        b.rotate(90, "z")
        er, fr = evaluate(b, calc)
        perm = a[::-1]
        ep, fp = evaluate(perm, calc)
        ok = (
            abs(er - e) < 1e-7
            and abs(ep - e) < 1e-7
            and np.allclose(
                fr, np.column_stack((-f[:, 1], f[:, 0], f[:, 2])), rtol=0, atol=1e-6
            )
            and np.allclose(fp, f[::-1], rtol=0, atol=1e-6)
        )
        results["symmetry"] = dict(status="PASS" if ok else "FAIL")
    checks = []
    rng = np.random.default_rng(seed)
    for frame in valid:
        a = frame.atoms
        _, force = evaluate(a, calc)
        direction = rng.normal(size=force.shape)
        direction /= np.linalg.norm(direction)
        errs = []
        for h in (0.001, 0.0003, 0.0001):
            b, c = a.copy(), a.copy()
            b.positions += h * direction
            c.positions -= h * direction
            errs.append(
                float(
                    abs(
                        (evaluate(b, calc)[0] - evaluate(c, calc)[0]) / (2 * h)
                        + np.sum(direction * force)
                    )
                )
            )
        momentum = float(np.linalg.norm(force.sum(0)))
        torque = (
            None
            if periodic
            else float(
                np.linalg.norm(
                    np.cross(a.positions - a.positions.mean(0), force).sum(0)
                )
            )
        )
        checks.append(
            dict(
                id=frame.id,
                errors_eV_A=errs,
                net_force_eV_A=momentum,
                torque_eV=torque,
                passed=bool(
                    np.median(errs) <= 0.005
                    and momentum < 1e-6
                    and (torque is None or torque < 1e-6)
                ),
            )
        )
    c = spec["basis"]["cutoff"]
    val, grad = radial(np.array([c - 1e-7, c]), c, spec["basis"]["width"])
    smooth = bool(np.max(abs(val)) < 1e-8 and np.max(abs(grad)) < 1e-5)
    passed = (
        smooth
        and all(x["status"] == "PASS" for x in results.values())
        and all(row["passed"] for row in checks)
    )
    return dict(passed=passed, cutoff_smooth=smooth, directional=checks, **results)


def transfer(fits, pool, valid, arms, limits):
    from .grouped import rank

    results = []
    for name in sorted({f.system for f in valid}):
        held = {f.parent for f in pool if f.system == name}
        other = [f for f in pool if f.parent not in held]
        if len({f.parent for f in other}) >= 2:
            choice, _ = rank(fits, other, arms, limits)
            arm = arms[choice]
            rows = fits.errors(
                [f for f in valid if f.system == name], fits.fit(other, arm), arm
            )
            results.append(
                dict(held_system=name, choice=choice, **metrics(rows, limits))
            )
    return results


def explore(pool, excluded, models, seed, attempts):
    """Retain disjoint high-disagreement unlabeled proposals. No truth lookup."""
    rng = np.random.default_rng(seed)
    seen = [geometry_key(f.atoms) for f in excluded]
    ranked = []
    for k in range(attempts):
        parent = pool[k % len(pool)]
        original = parent.atoms
        groups = _water_groups(original)
        forces = np.array([evaluate(original, model)[1] for model in models])
        center = int(np.argmax(np.linalg.norm(forces.std(0), axis=1)))
        a, op = _perturb(original, center, groups, bool(k % 2), rng)
        if groups and k % 3 == 2 and original.pbc.all():
            # Preserve each molecule's geometry during small volume changes.
            a = original.copy()
            scale = rng.choice([0.98, 1.02])
            a.set_cell(a.cell.array * scale)
            for g in groups:
                a.positions[g] += (scale - 1) * original.positions[g[0]]
                bonds = original.get_distances(g[0], g[1:], vector=True, mic=True)
                a.positions[g[1:]] = a.positions[g[0]] + bonds
            op = "volume"
        if not _safe(a, original, groups):
            continue
        a.info = {
            k: original.info[k]
            for k in ("total_charge_e", "spin", "dipole_origin_A")
            if k in original.info
        }
        for key in list(a.arrays):
            if key not in ("numbers", "positions", "masses"):
                del a.arrays[key]
        x = geometry_key(a)
        if any(np.max(abs(x - y)) < 1e-5 for y in seen):
            continue
        seen.append(x)
        predicted = np.array([evaluate(a, model)[1] for model in models])
        score = float(np.linalg.norm(predicted.std(0), axis=1).max())
        a.info.update(
            role="proposal",
            group_id=parent.parent,
            parent_id=parent.id,
            operation=op,
            spread_eV_A=score,
        )
        ranked.append((score, a))
    return [a for score, a in sorted(ranked, key=lambda x: -x[0])[:4]]


def run_md(spec, frame, policy, seed):
    a = frame.atoms.copy()
    water = policy["water"]
    topology = infer_molecules(a) if water else None
    a.calc = Potential(spec)
    mass = a.get_masses()[:, None]
    v = np.random.default_rng(seed).normal(size=(len(a), 3)) / np.sqrt(mass)
    v -= np.average(v, axis=0, weights=mass[:, 0])
    a.set_velocities(
        v
        * np.sqrt(
            (3 * len(a) - 3) * units.kB * policy["temperature_K"] / np.sum(mass * v * v)
        )
    )
    md = VelocityVerlet(a, policy["dt_fs"] * units.fs)
    rows = []
    snapshots = []
    pressure = []
    failure = None
    try:
        for step in range(policy["steps"] + 1):
            if step:
                md.run(1)
            e = a.get_potential_energy()
            k = a.get_kinetic_energy()
            force = float(np.linalg.norm(a.get_forces(), axis=1).max())
            temp = float(2 * k / ((3 * len(a) - 3) * units.kB))
            if (
                not np.isfinite([e, k, force, temp]).all()
                or temp > policy["temperature_K"] * 3
                or force > 100
            ):
                raise ValueError("Nonfinite state, overheating or excessive forces")
            if topology:
                validate_molecules(a, topology)
            rows.append([step * policy["dt_fs"], e, k, temp, force])
            if step and step % policy["stride"] == 0:
                snapshots.append(a.copy())
                if water:
                    pressure.append(
                        float(
                            -np.mean(a.get_stress(include_ideal_gas=True)[:3])
                            / units.GPa
                        )
                    )
    except (ValueError, FloatingPointError) as exc:
        failure = str(exc)
    drift = (
        drift_uncertainty(*np.array(rows).T[:3], len(a)) if len(rows) >= 10 else None
    )
    passed = bool(
        failure is None
        and drift
        and drift["max_total_energy_excursion_eV_per_atom"] * 1000
        <= policy["max_drift_meV_atom"]
    )
    result = dict(
        initial=frame.id,
        trace_columns=["fs", "potential_eV", "kinetic_eV", "K", "max_force_eV_A"],
        trace=rows,
        drift=drift,
        passed=passed,
        failure=failure,
    )
    if water:
        result.update(
            molecules=len(topology),
            fixed_density_g_ml=float(mass.sum() * units._amu * 1e27 / a.get_volume()),
            volume_A3=float(a.get_volume()),
        )
        if snapshots:
            result["water"] = water_observations(frame.atoms, snapshots, topology)
            result["water"]["mean_instantaneous_pressure_GPa"] = float(
                np.mean(pressure)
            )
            result["rdf"] = radial_distribution(
                snapshots,
                bins=60,
                rmax=min(
                    6.0,
                    0.49 / np.linalg.norm(np.linalg.inv(a.cell.array), axis=0).max(),
                ),
            )
    return result


def water_observations(start, snapshots, topology):
    """Geometric hydrogen bonds and oxygen displacement. No transport extrapolation."""
    oxygen = np.array([row[0] for row in topology])
    donors = []
    msd = []
    for a in snapshots:
        pairs = 0
        for o, h1, h2 in topology:
            vec = a.get_distances(o, oxygen[oxygen != o], mic=True, vector=True)
            d = np.linalg.norm(vec, axis=1)
            v = vec[d <= 3.5]
            if len(v):
                bonds = a.get_distances(o, [h1, h2], mic=True, vector=True)
                cos = (bonds @ v.T) / np.outer(
                    np.linalg.norm(bonds, axis=1), np.linalg.norm(v, axis=1)
                )
                pairs += int(np.sum(cos >= np.cos(np.deg2rad(30))))
        donors.append(pairs / len(oxygen))
        msd.append(
            float(
                np.mean(
                    np.sum((a.positions[oxygen] - start.positions[oxygen]) ** 2, axis=1)
                )
            )
        )
    return dict(mean_donated_bonds=float(np.mean(donors)), oxygen_msd_A2=msd)
