"""Optional native teachers share exactly the search train/tune assignment."""

from dataclasses import replace
from ..study import models
from ..study.storage import local_payload
from .measure import errors, profile


def native_teacher(out, protocol, name, train, tune):
    cfg = protocol["policy"]
    spec = cfg["models"][name]
    if spec["family"] not in ("nep", "qnep", "mace", "mace_les"):
        raise ValueError("Designate a native study model")
    folder = out / "native" / name

    def labels(items):
        return {
            f.id: dict(
                energy=f.atoms.get_potential_energy(), forces=f.atoms.get_forces()
            )
            for f in items
        }

    meta = models.train(
        folder,
        cfg,
        spec,
        train,
        labels(train),
        [replace(f, role="valid") for f in tune],
        labels(tune),
        cfg["methods"][cfg["target"]]["id"],
    )
    calc = models.calculator(local_payload(folder, meta["file"]), meta)
    stats = errors(calc, tune, cfg["accuracy"])
    timing = profile(
        calc,
        tune[0].atoms,
        "cuda",
        protocol["auto"]["repeats"],
        protocol["options"]["dt_fs"],
    )
    return calc, dict(
        name=name, meta=meta, metrics=stats, timing=timing, accepted=stats["ratio"] <= 1
    )
