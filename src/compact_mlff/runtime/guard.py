"""Geometry diagnostics and local force response in ASE units. No reference calls."""

from itertools import combinations

import numpy as np
from ase.data import covalent_radii
from ase.io import write as export

from ..study.chemistry import geometry_key
from ..study.schema import fields, number
from ..study.storage import inventory, read, write


def settings(raw):
    p = dict(
        mode="fixed",
        bond_factor=1.18,
        stretch=0.35,
        angle_deg=50.0,
        gap_A=0.2,
        lookahead=1.0,
        stiffness=200.0,
        window=3,
    )
    fields(raw, [], p)
    p.update(raw)
    if p["mode"] not in ("fixed", "reactive"):
        raise ValueError("Unknown topology mode")
    for key in set(p) - {"mode"}:
        number(p[key], key, key == "window")
    if p["angle_deg"] > 180 or p["lookahead"] > 5:
        raise ValueError("Invalid physical monitoring range")
    return p


def distances(a):
    if not np.isfinite(a.positions).all():
        raise ValueError("Invalid coordinates")
    d = a.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return d


def topology(a, p):
    radii = covalent_radii[a.numbers]
    matrix = distances(a) < p["bond_factor"] * (radii[:, None] + radii)
    return [np.flatnonzero(row) for row in matrix]


def curvature(a, atom, direction, calc):
    """Directional energy curvature from a central force difference."""
    values = []
    for sign in (-1, 1):
        trial = a.copy()
        trial.positions[atom] += sign * 0.001 * direction
        trial.calc = calc
        values.append(float(trial.get_forces()[atom] @ direction))
    return (values[0] - values[1]) / 0.002


def inspect(reference, previous, a, p, calc=None):
    if len(a) < 2 or any(
        not np.array_equal(b.numbers, a.numbers) for b in (reference, previous)
    ):
        raise ValueError("Atom order or composition changed")
    original = topology(reference, p)
    current = topology(a, p)
    d0 = distances(reference)
    d = distances(a)
    first, second = np.unravel_index(d.argmin(), d.shape)
    if d0.min() < 0.35 or d[first, second] < 0.35:
        raise ValueError("Severe atomic overlap")
    signals = [(0.5 / d[first, second], "collision", first, second)]
    lengths = []
    angles = []
    fixed = p["mode"] == "fixed"
    for i, adj in enumerate(original):
        for j in adj:
            if j < i:
                continue
            lengths.append(d[i, j])
            if fixed:
                signals.append(
                    (abs(d[i, j] / d0[i, j] - 1) / p["stretch"], "bond_strain", i, j)
                )
        if not fixed:
            continue
        for j, k in combinations(adj, 2):
            angle = a.get_angle(j, i, k, mic=True)
            angles.append(angle)
            signals.append(
                (
                    abs(angle - reference.get_angle(j, i, k, mic=True))
                    / p["angle_deg"],
                    "angle_strain",
                    j,
                    i,
                )
            )
    h = np.flatnonzero(a.numbers == 1)
    acceptors = np.flatnonzero(np.isin(a.numbers, [7, 8, 9]))
    gap = None
    if len(h) and len(acceptors) >= 2:
        pair = d[np.ix_(h, acceptors)]
        order = pair.argsort(axis=1)[:, :2]
        x, y = acceptors[order].T
        margins = d[h, y] - d[h, x]
        old = distances(previous)
        change = margins - (old[h, y] - old[h, x])
        predicted = margins + p["lookahead"] * np.minimum(0.0, change)
        ids = np.flatnonzero(d[h, y] < 1.65)
        if len(ids):
            j = ids[np.argmin(predicted[ids])]
            gap = dict(
                atom=int(h[j]),
                donor=int(x[j]),
                acceptor=int(y[j]),
                distance_A=float(margins[j]),
                forecast_A=float(predicted[j]),
            )
            if fixed:
                signals.append(
                    (
                        p["gap_A"] / max(0.001, predicted[j]),
                        "hydrogen_sharing",
                        h[j],
                        y[j],
                    )
                )
    value, kind, i, j = max(signals, key=lambda v: v[0])
    direction = a.get_distance(i, j, mic=True, vector=True)
    direction /= np.linalg.norm(direction)
    k = None
    if calc is not None:
        k = curvature(a, i, direction, calc)
        if not np.isfinite(k):
            raise ValueError("Invalid curvature")
        if abs(k) / p["stiffness"] > value:
            value, kind = abs(k) / p["stiffness"], "stiffness"

    def bounds(values):
        return [float(min(values)), float(max(values))] if values else None

    return dict(
        atom=int(i),
        partner=int(j),
        signal=kind,
        score=float(value),
        warning=bool(value >= 1),
        bonds=len(lengths),
        bond_A=bounds(lengths),
        angles_deg=bounds(angles),
        coordination=np.bincount([len(v) for v in current]).tolist(),
        changed_sites=sum(
            not np.array_equal(x, y) for x, y in zip(original, current, strict=True)
        ),
        gap=gap,
        curvature_eV_A2=k,
    )


def shift(a, row, step):
    b = a.copy()
    i, j = row["atom"], row["partner"]
    v = b.get_distance(i, j, mic=True, vector=True)
    b.positions[i] += step * v / np.linalg.norm(v)
    b.info = dict(role="proposal", operation=row["signal"])
    return b


def diagnose(folder, out, library=None):
    from contextlib import nullcontext

    from ase.io import read as load

    from ..data.split import sha256
    from .bridge import Native
    from .campaign_audit import audit
    from .lammps import endpoint

    if out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Keep replay outside the verified campaign")
    r = audit(folder)
    protocol = read(folder / "protocol.json")
    p = protocol["policy"]
    if library and sha256(library) != protocol["tools"]["libcompactmlff.so"]:
        raise ValueError("Library does not match recorded build")
    cfg = settings(p.get("guard") or {})
    rows = []
    trajectory = []
    first = None
    for h in r["history"]:
        block = (
            folder
            / f"round-{h['round']}"
            / ("trial" if h["decision"] == "REVISED" else "md")
        )
        if not (block / "segment.json").is_file():
            break
        if not trajectory:
            reference = load(
                block / "atoms.data", format="lammps-data", atom_style="atomic"
            )
            trajectory.append(reference)
        a = endpoint(block, reference)
        with (
            Native(block / "model.cmlff", library) if library else nullcontext() as calc
        ):
            row = inspect(reference, trajectory[-1], a, cfg, calc)
        trajectory.append(a)
        row.update(
            step=(h["round"] + 1) * p["steps"],
            model=h["active"],
            decision=h["decision"],
        )
        if row["warning"] and first is None:
            first = len(rows)
        rows.append(row)
    if not rows:
        raise ValueError("No completed MD segment")
    out.mkdir(parents=True)
    result = dict(
        scope="development",
        source=sha256(folder / "CONTENTS.json"),
        policy=cfg,
        rows=rows,
        live_calls=0,
        first_warning=rows[first]["step"] if first is not None else None,
    )
    if first is not None:
        event = trajectory[first + 1]
        export(
            out / "precursors.extxyz",
            trajectory[max(0, first + 1 - cfg["window"]) : first + 2],
        )
        candidates = []
        for dx in (-0.05, -0.025, 0.025, 0.05):
            b = shift(event, rows[first], dx)
            if geometry_key(b).min() >= p["min_contact_A"]:
                candidates.append(b)
        if candidates:
            export(out / "proposals.extxyz", candidates)
    if rows[-1]["gap"] and rows[-1]["gap"]["distance_A"] < cfg["gap_A"]:
        site = rows[-1]["gap"]["atom"]
        hits = [
            r["step"]
            for r in rows[:-1]
            if r["gap"]
            and r["gap"]["atom"] == site
            and r["gap"]["forecast_A"] <= cfg["gap_A"]
        ]
        result["terminal_site"] = site
        result["same_site_warning_steps"] = hits
        export(out / "terminal-window.extxyz", trajectory[-cfg["window"] - 1 :])
        focus = rows[-1]["gap"]
        export(
            out / "terminal-proposals.extxyz",
            [
                shift(
                    trajectory[-1],
                    dict(atom=site, partner=focus["acceptor"], signal="sharing_scan"),
                    dx,
                )
                for dx in (-0.08, -0.04, 0.04, 0.08)
            ],
        )
    write(out / "diagnosis.json", result)
    write(out / "CONTENTS.json", inventory(out))
    return dict(
        first_warning=result["first_warning"],
        steps=rows[-1]["step"],
        decision=r["status"],
        live_calls=0,
    )


def monitor(a, previous, parent, model, lib, p, row):
    from .bridge import Native

    with Native(model, lib) as calc:
        check = inspect(parent.atoms, previous, a, p["guard"], calc)
    row.update(physical=check, proxy_score=row["score"])
    if check["score"] > row["score"]:
        row.update(atom=check["atom"], score=check["score"])
    row["trigger"] = bool(row["trigger"] or check["warning"])
    row["diagnosis"] = (
        check["signal"]
        if check["warning"]
        else (
            "coverage"
            if row["novelty"] > p["radius"]
            else "disagreement"
            if row["trigger"]
            else "within_limits"
        )
    )


def verify_row(row):
    physical = row["physical"]
    expected = max(row["proxy_score"], physical["score"])
    if (
        physical["warning"] != (physical["score"] >= 1)
        or row["score"] != expected
        or row["trigger"] != (physical["warning"] or row["proxy_score"] > 1)
    ):
        raise ValueError("Inconsistent physical warning")


def rank(options, event, p):
    """Equal per-atom cost within a campaign. Favor the observed event over extrapolation."""
    for a, row in options:
        expected = len(a) * p.get("reference", {}).get("cost", 1.0)
        row["focus_atom"] = event["atom"]
        if row["source"] == "endpoint":
            row.update(
                physical=event["physical"],
                trigger=event["trigger"],
                score=event["score"],
                atom=event["atom"],
            )
        row["estimated_cost"] = expected
        row["utility_per_cost"] = (
            max(row["score"], event["score"] if row["source"] == "endpoint" else 0.0)
            / expected
        )
        row["diagnosis"] = event["diagnosis"]
    return sorted(
        options,
        key=lambda item: (
            item[1]["source"] != "endpoint",
            -item[1]["utility_per_cost"],
        ),
    )


def verify(out):
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed diagnosis evidence")
    r = read(out / "diagnosis.json")
    rows = r["rows"]
    if (
        not rows
        or r["live_calls"] != 0
        or any(row["warning"] != (row["score"] >= 1) for row in rows)
        or r["first_warning"]
        != next((row["step"] for row in rows if row["warning"]), None)
    ):
        raise ValueError("Inconsistent geometry warnings")
    return dict(first_warning=r["first_warning"], steps=rows[-1]["step"], live_calls=0)
