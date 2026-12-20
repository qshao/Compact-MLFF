"""Stratify validation errors by the pre-existing water MD guard."""


import numpy as np
from compact_mlff.latent.experiment import inputs
from compact_mlff.physics.water import infer_molecules
from compact_mlff.study.storage import read, write

from capacity_tails import DEST, distribution
from common import ROOT


def geometry(a):
    d = a.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    o = a.numbers == 8
    oh = np.sort(d[~o][:, o], axis=1)
    reason = None
    try:
        infer_molecules(a)
    except ValueError as exc:
        reason = str(exc)
    return {
        "id": a.info["config_id"],
        "min_oo": float(d[o][:, o].min()),
        "max_nearest_oh": float(oh[:, 0].max()),
        "min_oh_gap": float((oh[:, 1] - oh[:, 0]).min()),
        "assignment_error": reason,
    }


def scope(frames, records):
    if [a["id"] for a in frames] != [r["id"] for r in records]:
        raise ValueError("Frame alignment error")
    mask = np.array([a["assignment_error"] is None for a in frames])
    output = {}
    for name, subset in [
        ("assigned", mask),
        ("unassigned", ~mask),
        ("all", np.ones_like(mask)),
    ]:
        indices = np.flatnonzero(subset)
        if not indices.size:
            continue
        block = [records[k] for k in indices]
        errors = np.array([r["frame_rmse"] for r in block])
        peaks = np.array([r["max_vector"] for r in block])
        output[name] = {
            "count": len(block),
            "component_rmse": float(np.sqrt(np.mean(errors**2))),
            "frame": distribution(errors),
            "peak_atom": distribution(peaks),
            "worst_frame": block[int(errors.argmax())]["id"],
            "worst_atom_frame": block[int(peaks.argmax())]["id"],
        }
    return output


def run():
    path = DEST.parent / "geometry.json"
    if not path.exists():
        valid = inputs(ROOT / "data/normalized/water_v1", 1, 158)[0]["valid"]
        write(path, [geometry(a) for a in valid])
    geometries = read(path)
    for p in sorted(DEST.glob("*.json")):
        d = scope(geometries, read(p)["frames"])
        write(DEST.parent / "strata" / p.name, d)
        print(
            p.stem,
            [
                (
                    k,
                    r["count"],
                    round(r["component_rmse"], 4),
                    round(r["frame"]["max"], 4),
                    r["worst_frame"],
                )
                for k, r in d.items()
            ],
        )


if __name__ == "__main__":
    run()
