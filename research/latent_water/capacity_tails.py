"""Compare per-atom, per-frame and worst-case errors without opening test labels."""

from pathlib import Path

import numpy as np
import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import Config, graph
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import read, write

from archived_comparison import compare
from capacity import restore
from common import ROOT
from train_study import residuals

DEST = Path("evidence/capacity/tails")


def distribution(values):
    x = np.asarray(values).ravel()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid errors")
    count = int(np.ceil(0.05 * len(x)))
    return {
        "mean": float(x.mean()),
        **{f"p{q}": float(np.percentile(x, q)) for q in (50, 75, 95, 99)},
        "max": float(x.max()),
        "worst_5pct_mean": float(np.sort(x)[-count:].mean()),
    }


def summary(df, de, ids, symbols):
    if df.shape != (len(ids), len(symbols), 3) or de.shape != (len(ids),):
        raise ValueError("Prediction layout mismatch")
    atom = np.linalg.norm(df, axis=2)
    component = np.sqrt((df**2).mean((1, 2)))
    maximum = atom.max(1)
    extreme = int(maximum.argmax())
    worst = int(component.argmax())
    rows = []
    for k, config_id in enumerate(ids):
        j = int(atom[k].argmax())
        rows.append(
            {
                "id": config_id,
                "frame_rmse": float(component[k]),
                "max_vector": float(maximum[k]),
                "atom_index": j,
                "species": symbols[j],
                "abs_meV_atom": float(abs(de[k])),
            }
        )
    return {
        "component_rmse": float(np.sqrt((df**2).mean())),
        "energy_rmse": float(np.sqrt((de**2).mean())),
        "frame_rmse": distribution(component),
        "max_atom_per_frame": distribution(maximum),
        "atom_vector": distribution(atom),
        "energy_abs": distribution(abs(de)),
        "worst_atom_frame": extreme,
        "worst_rmse_frame": worst,
        "frames": rows,
    }


def rows(frames):
    cache = Path("runs/full_cache")
    records = []
    for k, a in enumerate(frames):
        p = cache / f"valid-{k}.pt"
        if sha256(p) != read(p.with_suffix(".json"))["hash"]:
            raise ValueError("Invalid response")
        data = torch.load(p, weights_only=True, map_location="cpu")
        if data["id"] != a.info["config_id"]:
            raise ValueError("Validation mismatch")
        x, c, z, (i, j, s), _ = graph(a, Config())
        records.append(
            (
                x,
                c,
                z,
                i,
                j,
                s,
                data["response"],
                x.new_tensor(a.get_potential_energy()),
                x.new_tensor(a.arrays["force"]),
                None,
                None,
            )
        )
    return records


def run():
    frames, offset = inputs(ROOT / "data/normalized/water_v1", 1, 158)
    frames = frames["valid"]
    ids = [a.info["config_id"] for a in frames]
    symbols = frames[0].get_chemical_symbols()
    if not all(a.get_chemical_symbols() == symbols for a in frames):
        raise ValueError("Species order changed")

    def record(key, df, de, ref):
        d = summary(df, de, ids, symbols)
        if not np.allclose(
            [d["component_rmse"], d["energy_rmse"]],
            [ref["force_eV_A"], ref["energy_meV_atom"]],
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(key)
        d["model"] = ref["model"]
        write(DEST / f"{key}.json", d)
        print(
            key,
            *(round(d["frame_rmse"][k], 4) for k in ("p75", "p95", "p99", "max")),
            d["atom_vector"]["max"],
            flush=True,
        )

    for key, ref in compare(158)["models"].items():
        path = ROOT / f"runs/research_{key}_verified_001_validation/predictions.npz"
        if sha256(path) != ref["source"]:
            raise ValueError(key)
        with np.load(path, allow_pickle=False) as pred:
            df = pred["forces_eV_per_A"] - np.array([a.arrays["force"] for a in frames])
            de = 1000 * (
                (
                    pred["energy_eV"]
                    - np.array([a.get_potential_energy() for a in frames])
                )
                / len(symbols)
                - offset
            )
        record(key, df, de, ref)
    valid = None
    for p in sorted(Path("runs").glob("capacity[01]/*/fit.json")):
        key = p.parent.name
        ref = read(p)
        path = p.parent / "model.pt"
        if sha256(path) != ref["model"]:
            raise ValueError(key)
        out = DEST / f"{key}.json"
        if out.exists():
            if read(out)["model"] != ref["model"]:
                raise ValueError("Changed checkpoint")
            continue
        if valid is None:
            valid = rows(frames)
        calc = restore(path)
        calc.model.requires_grad_(False)
        errors = [residuals(calc.model, row, False, False) for row in valid]
        df = torch.stack([f for _, f in errors]).numpy()
        de = 1000 * (
            torch.stack([e.detach() for e, _ in errors]).numpy() + calc.offset - offset
        )
        record(key, df, de, ref)


if __name__ == "__main__":
    run()
