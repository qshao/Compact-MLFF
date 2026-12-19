"""Matched method calibration with a single training gauge, per-point recovery."""

import time
from pathlib import Path

import numpy as np

from compact_mlff.data.split import sha256
from compact_mlff.physics.base import content_hash

from .storage import read, write


def reference_engine(spec, directory, gpu):
    from compact_mlff_engines import GPUReference

    engine = spec["engine"]
    return GPUReference(engine, {engine: spec["settings"]}, directory, gpu)


def fingerprints(cfg, root, gpu):
    return {
        name: (
            content_hash(method)
            if method["engine"] in ("stored", "morse")
            else reference_engine(method, root, gpu).fingerprint()
        )
        for name, method in cfg["methods"].items()
    }


def stored(a, identifier):
    converged = a.info.get("converged", True)
    if not isinstance(converged, (bool, np.bool_)) or not converged:
        raise ValueError(f"Unconverged reference for {identifier}")
    if a.calc is None or "energy" not in a.calc.results:
        raise ValueError(f"Missing stored energy for {identifier}")
    f = a.calc.results.get("forces", a.arrays.get("force"))
    if f is None:
        raise ValueError(f"Missing stored forces for {identifier}")
    energy, forces = a.get_potential_energy(), np.asarray(f)
    if (
        np.ndim(energy) != 0
        or not np.isfinite(energy)
        or forces.shape != (len(a), 3)
        or not np.isfinite(forces).all()
    ):
        raise ValueError(f"Invalid stored label for {identifier}")
    return energy, forces


class Ledger:
    def __init__(self, root, cfg, gpu, methods):
        self.root, self.cfg, self.gpu, self.methods = root, cfg, gpu, methods
        self.used = {}
        self.debit = 0.0

    def get(self, frame, name):
        if frame.role not in ("pool", "valid"):
            raise ValueError("Only development frames may enter the study ledger")
        if frame.role == "valid" and name != self.cfg["target"]:
            raise ValueError("Validation must use the reference")
        key = (frame.id, name)
        if key in self.used:
            return self.used[key]
        if len(self.used) >= self.cfg["budget"]["max_calls"]:
            raise ValueError("Label budget exhausted")
        from .control import cost

        amount = cost(self.cfg, frame, name)
        if (
            self.debit + amount
            > self.cfg.get("convergence", {}).get("max_cost", np.inf) + 1e-10
        ):
            raise ValueError("Cost budget exhausted")
        spec = self.cfg["methods"][name]
        folder = self.root / "labels" / name / frame.id
        marker = folder / "verified.json"
        binding = dict(
            id=frame.id,
            geometry=frame.digest,
            role=frame.role,
            method=self.methods[name],
            name=name,
            group=frame.parent,
        )
        if not marker.exists():
            start = time.monotonic()
            raw = {}
            if spec["engine"] == "stored":
                energy, force = stored(frame.atoms, frame.id)
            elif spec["engine"] == "morse":
                from ase.calculators.morse import MorsePotential

                a = frame.atoms.copy()
                a.calc = MorsePotential(**spec["settings"])
                energy, force = a.get_potential_energy(), a.get_forces()
            else:
                calc = reference_engine(spec, folder, self.gpu)
                if calc.fingerprint() != binding["method"]:
                    raise ValueError("Reference implementation changed")
                result = calc.evaluate(frame.atoms)
                energy, force = result.energy_eV, result.forces_eV_per_A
                path = Path(result.diagnostics["directory"])
                data = read(path / "result.json")
                if (
                    data["structure_sha256"] != frame.digest
                    or content_hash(data["provenance"]) != binding["method"]
                    or data["units"] != ["eV", "eV/angstrom"]
                ):
                    raise ValueError("Calculation provenance mismatch")
                raw = dict(
                    directory=path.name,
                    files={
                        k: sha256(path / k)
                        for k in (
                            "result.json",
                            "engine.log",
                            "reference.extxyz",
                            "request.json",
                        )
                    },
                    warnings=[
                        s.strip()
                        for s in (path / "engine.log")
                        .read_text(errors="replace")
                        .splitlines()
                        if "warning" in s.lower()
                    ],
                )
            if (
                force.shape != (len(frame.atoms), 3)
                or not np.isfinite(force).all()
                or not np.isfinite(energy)
            ):
                raise ValueError("Invalid label dimensions or numerical result")
            point = dict(
                binding=binding,
                energy=float(energy),
                forces=force.tolist(),
                seconds=time.monotonic() - start,
                raw=raw,
            )
            write(marker, dict(point=point, digest=content_hash(point)))
        receipt = read(marker)
        point = receipt["point"]
        if point["binding"] != binding or receipt["digest"] != content_hash(point):
            raise ValueError(f"Changed label {key}")
        if point["raw"]:
            raw = point["raw"]
            if any(
                sha256(folder / raw["directory"] / f) != digest
                for f, digest in raw["files"].items()
            ):
                raise ValueError(f"Changed raw label {key}")
        self.debit += amount
        self.used[key] = point
        return point


def compare(cfg, anchors, ledger):
    """Fit one shift on the first pool geometry. Test transfer on the others."""
    target = cfg["target"]
    ref = [ledger.get(f, target) for f in anchors]
    results = {}
    a = cfg["accuracy"]
    for name, spec in cfg["methods"].items():
        points = [ledger.get(f, name) for f in anchors]
        shift = (ref[0]["energy"] - points[0]["energy"]) / len(anchors[0].atoms)
        energy, force, worst = [], [], []
        for f, t, p in zip(anchors, ref, points, strict=True):
            energy.append(
                1000 * abs((p["energy"] - t["energy"]) / len(f.atoms) + shift)
            )
            delta = 1000 * (np.array(p["forces"]) - t["forces"])
            force.append(float(np.sqrt(np.mean(delta**2))))
            worst.append(float(np.max(abs(delta))))
        observed = dict(
            energy_meV_atom=max(energy[1:]),
            force_meV_A=max(force),
            worst_meV_A=max(worst),
        )
        failed = [k for k, v in observed.items() if v > a[k] * a["method_fraction"]]
        results[name] = dict(
            offset_eV_atom=shift,
            checks=observed,
            failed=failed,
            cost=spec["cost"],
            measured_seconds=sum(p["seconds"] for p in points),
        )
    from compact_mlff.plugins import resolve

    scorer = resolve(cfg, "reference")
    if scorer:
        for name, row in results.items():
            if not row["failed"]:
                row["plugin_score"] = scorer(
                    name,
                    dict(cost=row["cost"], checks=row["checks"], target=name == target),
                )
    winner = min(
        (m for m in results if not results[m]["failed"]),
        key=lambda m: (
            -results[m].get("plugin_score", 0.0),
            results[m]["cost"],
            m != target,
            m,
        ),
    )
    return dict(
        selected=winner,
        anchor_ids=[f.id for f in anchors],
        target=target,
        methods=results,
    )
