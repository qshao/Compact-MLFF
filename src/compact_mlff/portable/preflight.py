"""Report independent offline and external prerequisites without starting a solver."""

from importlib import metadata
import os, subprocess
from pathlib import Path
import yaml
from ase.io import read as atoms_read
from ..study.inputs import load_inputs
from .ingest import dataset


def hardware():
    cards = []
    try:
        rows = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.splitlines()
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        for row in rows:
            i, uuid, free = map(str.strip, row.split(","))
            if i in ("0", "1") and (
                mask is None or {i, uuid}.intersection(mask.split(","))
            ):
                cards.append(dict(index=int(i), uuid=uuid, free_MiB=int(free)))
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    versions = {}
    for pkg in ("numpy", "ase", "pyscf", "gpu4pyscf", "mace-torch", "torch", "lammps"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    ram = next(
        (
            int(line.split()[1]) // 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable")
        ),
        None,
    )
    return dict(gpus=cards, available_MiB=ram, packages=versions)


def preflight(root, engines=None, *, smoke=None, gpu=0, output=None):
    root = Path(root)
    data = dataset(root)
    cfg = data["recipe"]
    host = hardware()
    rows = [
        a
        for role in ("pool", "valid", "proposal")
        if (root / (role + ".extxyz")).exists()
        for a in atoms_read(root / (role + ".extxyz"), index=":")
    ]
    result = dict(
        host=host,
        offline=dict(ready=data["ready"], action=data.get("action")),
        external={},
        calls=0,
    )
    if data["ready"]:
        result["offline"]["plan"] = load_inputs(root / "study.yaml")[2]
    if not rows:
        raise ValueError("No usable frames")
    result["elements"] = sorted({z for a in rows for z in a.get_chemical_symbols()})
    result["stored_properties"] = sorted(
        set.intersection(*(set(a.calc.results) if a.calc else set() for a in rows))
    )
    result["atom_count"] = sum(map(len, rows))
    specs = yaml.safe_load(Path(engines).read_text()) if engines else {}
    if smoke and (
        smoke not in specs
        or output is None
        or Path(output).resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(
            "Select a configured smoke engine and a separate log directory"
        )
    for name, spec in specs.items():
        issues = []
        result["external"][name] = status = dict(
            actions=issues, properties=["energy", "forces"]
        )
        if not any(
            c["index"] == gpu and c["free_MiB"] >= cfg.get("gpu_MiB", 1)
            for c in host["gpus"]
        ):
            issues.append(
                "Select a visible physical GPU with sufficient free memory or schedule externally"
            )
        if set(cfg.get("properties", ["energy", "forces"])) - set(status["properties"]):
            issues.append("Use a reference adapter supporting all requested properties")
        if name == "qe":
            for z in result["elements"]:
                if z not in spec.get("pseudopotentials", {}):
                    issues.append("Supply pseudopotential for " + z)
        if any(
            a.pbc.any() != (name in ("qe", "lammps")) or a.pbc.any() != a.pbc.all()
            for a in rows
        ):
            issues.append("Choose an engine matching all periodic boundaries")
        if any(spec.get(k, 0) != cfg[k] for k in ("charge", "spin")):
            issues.append("Match charge and spin to imported state")
        try:
            from compact_mlff_engines import GPUReference

            engine = GPUReference(name, specs, output or root, gpu)
            for a in rows:
                engine.validate(a)
            if not os.access(engine.recipe["executable"], os.X_OK):
                issues.append("Install executable at " + engine.recipe["executable"])
            if name == "pyscf" and not Path(engine.recipe["cuda"]).is_dir():
                issues.append("Set CUDA directory")
            status["fingerprint"] = engine.fingerprint()
        except (ImportError, ValueError, OSError, KeyError, TypeError) as exc:
            issues.append("Fix engine configuration: " + str(exc))
        status["ready"] = not issues
        if smoke == name and not issues:
            engine.evaluate(rows[0].copy()).validate(rows[0])
            result["calls"] += 1
            status["smoke_passed"] = True
    return result
