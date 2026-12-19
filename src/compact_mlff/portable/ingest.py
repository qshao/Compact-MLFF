"""Convert explicit development sources into hashed ASE records and study inputs."""

from pathlib import Path
import numpy as np
from ase import Atoms, units
from ase.io import iread, write as export
from ase.calculators.singlepoint import SinglePointCalculator
from ..data.split import sha256
from ..physics.base import content_hash
from ..study.inputs import development_path, load_inputs
from ..study.chemistry import geometry_key
from ..study.storage import write, read, inventory
from ..study.schema import read_config, fields
from .adapters import resolve

# ASE readers already convert native QE and LAMMPS metal units.
SCALES = {
    "ase": (1.0, 1.0),
    "atomic": (units.Hartree, units.Bohr),
    "ry-bohr": (units.Ry, units.Bohr),
}


def sources(path, s):
    fmt = s["format"]
    if fmt == "pyscf-json":
        for row in read(path):
            a = Atoms(row["symbols"], positions=row["positions"])
            a.info.update(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("symbols", "positions", "energy", "gradient")
                }
            )
            a.calc = SinglePointCalculator(
                a, energy=row["energy"], forces=-np.asarray(row["gradient"])
            )
            yield a
    elif fmt == "adapter":
        yield from resolve("reader", s["adapter"])[0](path, s.get("options", {}))
    elif fmt in ("extxyz", "traj", "espresso-out", "lammps-dump-text"):
        opts = {}
        if fmt == "lammps-dump-text":
            opts = dict(specorder=s["elements"], units="metal")
        yield from iread(path, format=fmt, **opts)
    else:
        raise ValueError("Unsupported format. Use a reader adapter.")


def convert(a, s, cfg):
    fmt = s["format"]
    unit = s["units"]
    if (
        unit not in SCALES
        or (fmt == "pyscf-json" and unit != "atomic")
        or (fmt in ("espresso-out", "traj", "lammps-dump-text") and unit != "ase")
    ):
        raise ValueError("Declare supported units for this reader")
    e, l = SCALES[unit]
    role = s["role"]
    if role not in ("pool", "valid", "proposal") or (
        fmt == "lammps-dump-text" and role != "proposal"
    ):
        raise ValueError("Require development roles and unlabeled LAMMPS proposals")
    if (
        a.info.get("role", role) != role
        or a.info.get("method", cfg["method"]) != cfg["method"]
    ):
        raise ValueError("Check role and reference method against original data")
    if (
        any(a.info.get(k, role) != role for k in ("split", "subset"))
        or a.info.get("scope", "development") != "development"
    ):
        raise ValueError("Require consistent development split metadata")
    if a.info.get("units", unit) != unit:
        raise ValueError("Resolve conflicting source units")
    group = s.get("group", a.info.get("group_id"))
    if (
        not isinstance(group, str)
        or not group.strip()
        or a.info.get("group_id", group) != group
    ):
        raise ValueError("Supply a consistent source trajectory group")
    q, spin = cfg["charge"], cfg["spin"]
    for k, v in (("charge", q), ("total_charge_e", q), ("spin", spin)):
        if a.info.get(k, v) != v:
            raise ValueError("Separate inconsistent charge or spin")
    if (
        a.constraints
        or a.get_initial_magnetic_moments().any()
        or (
            a.has("initial_charges")
            and not np.isclose(a.get_initial_charges().sum(), q)
        )
    ):
        raise ValueError("Resolve constraints or incompatible electronic state")
    b = Atoms(
        numbers=a.numbers, positions=a.positions * l, cell=a.cell.array * l, pbc=a.pbc
    )
    if (
        len(b) < 2
        or min(b.numbers) < 1
        or not np.isfinite(b.positions).all()
        or not np.isfinite(b.cell.array).all()
        or (b.pbc.any() and b.cell.rank < sum(b.pbc))
    ):
        raise ValueError("Repair geometry or cell")
    b.info.update(role=role, group_id=group, total_charge_e=q, spin=spin)
    electrons = int(b.numbers.sum()) - q
    if electrons <= 0 or electrons < spin or (electrons - spin) % 2:
        raise ValueError("Correct electron count and spin")
    if role == "proposal":
        return b
    convergence = a.info.get("converged", s.get("converged"))
    if (
        not isinstance(convergence, (bool, np.bool_))
        or not convergence
        or ("converged" in s and s["converged"] is not True)
    ):
        raise ValueError("Verify and record reference convergence")
    ids = a.arrays.get("atom_id", a.info.get("atom_ids", s.get("atom_ids")))
    rows = a.arrays.get("force_id", a.info.get("force_ids", s.get("force_ids")))
    if rows is not None or ids is not None:
        if (
            ids is None
            or rows is None
            or len(ids) != len(b)
            or len(set(ids)) != len(b)
            or list(ids) != list(rows)
        ):
            raise ValueError("Align atom and force IDs before import")
        if any(not isinstance(k, (int, np.integer)) for k in ids):
            raise ValueError("Supply integer atom IDs")
        b.new_array("source_index", np.asarray(ids, dtype=int))
    results = a.calc.results if a.calc else {}
    f = np.asarray(results.get("forces", a.arrays.get("force")), float) * e / l
    energy = float(results["energy"]) * e
    if f.shape != (len(b), 3) or not np.isfinite(f).all() or not np.isfinite(energy):
        raise ValueError("Provide finite energy and ordered forces")
    labels = dict(energy=energy, forces=f)
    if "stress" in results:
        stress = a.get_stress() * e / l**3
        if not b.pbc.all() or not np.isfinite(stress).all():
            raise ValueError("Supply finite periodic ASE stress")
        if "strain_probe" in s:
            probe = s["strain_probe"]
            if probe["axis"] not in (0, 1, 2) or not 0 < probe["step"] < 1:
                raise ValueError("Use positive normal strain step and Cartesian axis")
            slope = (probe["plus_eV"] - probe["minus_eV"]) / (
                2 * probe["step"] * b.get_volume()
            )
            if not np.isclose(slope, stress[probe["axis"]], rtol=0.05, atol=1e-5):
                raise ValueError(
                    "Check stress sign and units against energy derivative"
                )
        labels["stress"] = stress
    elif "strain_probe" in s:
        raise ValueError("Supply stress for the requested strain check")
    dip = results.get("dipole", a.info.get("dipole"))
    if dip is not None:
        origin = np.asarray(s.get("origin_A", [0.0, 0.0, 0.0]), float)
        if (
            b.pbc.any()
            or origin.shape != (3,)
            or not np.isfinite(origin).all()
            or (q and "origin_A" not in s)
        ):
            raise ValueError("Specify molecular dipole origin for charged systems")
        b.info["dipole_origin_A"] = origin
        labels["dipole"] = np.asarray(dip) * l
        if labels["dipole"].shape != (3,) or not np.isfinite(labels["dipole"]).all():
            raise ValueError("Repair dipole")
    b.calc = SinglePointCalculator(b, **labels)
    b.info.update(method=cfg["method"], converged=True)
    return b


def dataset(root):
    root = Path(root)
    if any(p.is_symlink() for p in root.rglob("*")) or inventory(root) != read(
        root / "CONTENTS.json"
    ):
        raise ValueError("Changed imported data")
    return read(root / "manifest.json")


def ingest(recipe, out):
    recipe = Path(recipe)
    cfg = read_config(recipe)
    fields(
        cfg,
        ["scope", "version", "charge", "spin", "sources", "method", "accuracy"],
        ["cutoff", "settings", "properties", "gpu_MiB", "budget"],
    )
    for spec in cfg["sources"]:
        fields(
            spec,
            ["path", "format", "units", "role"],
            [
                "converged",
                "atom_ids",
                "force_ids",
                "origin_A",
                "group",
                "strain_probe",
                "elements",
                "adapter",
                "options",
            ],
        )
    if (
        cfg["version"] != 1
        or cfg["scope"] != "development"
        or not isinstance(cfg["method"], str)
        or not cfg["method"].strip()
        or not cfg["sources"]
    ):
        raise ValueError("Use a version 1 named development recipe")
    if type(cfg["charge"]) != int or type(cfg["spin"]) != int or cfg["spin"] < 0:
        raise ValueError("Specify integer charge and nonnegative spin")
    out = Path(out)
    out.mkdir(parents=True)
    groups, seen, records, rejected, files = {}, {}, [], [], []
    buckets = {k: [] for k in ("pool", "valid", "proposal")}
    for s in cfg["sources"]:
        path = development_path(recipe.parent / s["path"])
        digest = sha256(path)
        files.append(
            dict(
                source=s,
                sha256=digest,
                scale=SCALES.get(s["units"]),
                adapter=resolve("reader", s["adapter"])[1]
                if s["format"] == "adapter"
                else None,
            )
        )
        count = 0
        for i, a in enumerate(sources(path, s)):
            count += 1
            origin = dict(file=len(files) - 1, index=i)
            try:
                b = convert(a, s, cfg)
                role = b.info["role"]
                group = b.info["group_id"]
                if groups.setdefault(group, role) != role:
                    raise ValueError("Keep trajectory in one split")
                key = (tuple(sorted(b.numbers)), tuple(b.pbc))
                x = geometry_key(b)
                for old, c in seen.setdefault(key, []):
                    if np.max(abs(old - x)) <= 1e-5:
                        if (
                            c.calc
                            and b.calc
                            and (
                                abs(c.calc.results["energy"] - b.calc.results["energy"])
                                > 1e-6
                                or not np.allclose(
                                    c.calc.results["forces"], b.calc.results["forces"]
                                )
                            )
                        ):
                            raise ValueError("Resolve conflicting duplicate labels")
                        raise ValueError("Remove duplicate geometry or split overlap")
                seen[key].append((x, b))
                ident = content_hash(
                    [
                        digest,
                        i,
                        cfg["method"],
                        cfg.get("settings", {}),
                        cfg["charge"],
                        cfg["spin"],
                        s["units"],
                        s["format"],
                        s.get("options"),
                        s.get("origin_A"),
                        files[-1]["adapter"],
                        b.numbers.tolist(),
                        b.positions.tolist(),
                        b.cell.tolist(),
                        b.pbc.tolist(),
                        {k: np.asarray(v).tolist() for k, v in b.calc.results.items()}
                        if b.calc
                        else {},
                    ]
                )
                b.info["record_id"] = ident
                records.append(
                    dict(
                        **origin,
                        id=ident,
                        role=role,
                        group=group,
                        symbols=b.get_chemical_symbols(),
                        cell=b.cell.tolist(),
                        pbc=b.pbc.tolist(),
                        labels=sorted(b.calc.results) if b.calc else [],
                    )
                )
                buckets[role].append(b)
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                ZeroDivisionError,
            ) as exc:
                rejected.append(dict(**origin, reason=str(exc)))
        if not count:
            rejected.append(
                dict(file=len(files) - 1, reason="Supply a nonempty trajectory")
            )
        if digest != sha256(path):
            raise ValueError("Input changed during import")
    for name, frames in buckets.items():
        if frames:
            export(out / (name + ".extxyz"), frames)
    summary = dict(
        version=1,
        scope="development",
        recipe=cfg,
        files=files,
        records=records,
        quarantine=rejected,
        ready=False,
    )
    if rejected or len(buckets["pool"]) < 2 or not buckets["valid"]:
        summary["action"] = (
            "Resolve quarantined rows and supply at least two pool frames and independent validation"
        )
    else:
        study = dict(
            scope="development",
            seed=17,
            cutoff=cfg.get("cutoff", 5.0),
            radius=0.15,
            systems=dict(
                sample=dict(pool="pool.extxyz", valid="valid.extxyz", weight=1.0)
            ),
            methods=dict(reference=dict(engine="stored", id=cfg["method"], cost=1)),
            target="reference",
            models=dict(pair8=dict(family="pair", width=8)),
            accuracy=cfg["accuracy"],
            budget=dict(
                calibration=2,
                rounds=1,
                batch=1,
                max_calls=len(buckets["pool"]) + len(buckets["valid"]),
                stop_when_met=False,
            ),
        )
        if cfg["charge"] or cfg["spin"]:
            study["chemistry"] = dict(charge=cfg["charge"], spin=cfg["spin"])
        if "budget" in cfg:
            study["budget"] = cfg["budget"]
        candidate = out / "draft.yaml"
        write(candidate, study)
        try:
            summary["plan"] = load_inputs(candidate)[2]
            candidate.rename(out / "study.yaml")
            summary["ready"] = True
        except ValueError as exc:
            summary["action"] = str(exc)
    write(out / "manifest.json", summary)
    write(out / "CONTENTS.json", inventory(out))
    return summary
