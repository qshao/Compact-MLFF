"""Native backend adapters for training and evaluation."""

import tempfile
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from compact_mlff.data.split import sha256

from .storage import write


def native_fit(folder, cfg, spec, training, labels, validation, target, method):
    from compact_mlff.backends.mace import MACEBackend
    from compact_mlff.backends.nep import NEPBackend
    from compact_mlff.data.energy_gauge import EnergyGauge
    from compact_mlff.data.extxyz import read_records, write_records
    from compact_mlff.data.pipeline import verify_roundtrip
    from compact_mlff.data.schema import Record
    from compact_mlff.project import project_root

    family = spec["family"]
    native = family in ("nep", "qnep")
    backend = NEPBackend() if native else MACEBackend()
    key = "nep" if native else "mace"
    offset = np.mean([labels[f.id]["energy"] / len(f.atoms) for f in training])
    gauge = EnergyGauge(float(offset), tuple(f.id for f in training))
    files, splits = {}, {}
    for role, subset, data in [("train", training, labels), ("valid", validation, target)]:
        rows = []
        for f in subset:
            a = f.atoms.copy()
            for k in ("force", "forces"):
                a.arrays.pop(k, None)
            rows.append(
                Record(f.id, a, data[f.id]["energy"], np.array(data[f.id]["forces"]), f.parent)
            )
        path = folder / (role + ".xyz")
        if not path.exists():
            write_records(path, rows, gauge, key)
        verify_roundtrip(rows, read_records(path, gauge, key))
        files[role] = dict(path=str(path), sha256=sha256(path))
        splits[role] = [r.id for r in rows]
    manifest = folder / "dataset.json"
    write(
        manifest,
        dict(
            schema="study_development_v1",
            files={key: files},
            splits=splits,
            groups={f.id: f.parent for f in training + validation},
            provenance=dict(total_charge_e=0, method=method),
            final_holdout_available=False,
            energy_gauge=dict(
                offset_eV_per_atom=gauge.offset_eV_per_atom, fitted_ids=gauge.fitted_ids
            ),
        ),
    )
    params = dict(manifest=str(manifest), seed=cfg["seed"], cutoff_A=cfg["cutoff"])
    if native:
        params.update(
            neurons=spec["width"],
            generations=spec["steps"],
            population=16,
            output_interval=50,
            checkpoint_generations=50,
            long_range=family == "qnep",
        )
    else:
        params.update(
            channels=spec["width"],
            epochs=spec["steps"],
            batch_size=min(4, len(training)),
            architecture="MACELES" if family == "mace_les" else "MACE",
            les_arguments=str(project_root() / "configs/les_charge_only.yaml"),
        )
    artifact = backend.train(params, Path(tempfile.mkdtemp(dir=folder, prefix="attempt-")) / "fit")
    return artifact.model_path, gauge.offset_eV_per_atom


class NativeCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, path, family, offset):
        super().__init__()
        self.single_precision = family in ("nep", "qnep")
        self.offset = offset
        if family in ("nep", "qnep"):
            from types import SimpleNamespace

            from compact_mlff.backends.nep import create_calculator, verify_nep_header

            verify_nep_header(path, family == "qnep")
            self.engine = create_calculator(SimpleNamespace(model_path=path, backend=family))
        else:
            from mace.calculators import MACECalculator

            from compact_mlff.backends.les import assert_model_architecture

            self.engine = MACECalculator(
                model_paths=str(path), device="cuda", default_dtype="float64"
            )
            assert_model_architecture(
                self.engine.models[0],
                dict(architecture="MACELES" if family == "mace_les" else "MACE"),
            )

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = atoms.copy()
        a.calc = self.engine
        self.results = dict(
            energy=a.get_potential_energy() + len(a) * self.offset, forces=a.get_forces()
        )
