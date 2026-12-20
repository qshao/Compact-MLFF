"""Verify the completed study, preserve per-seed outcomes and report paired differences."""

from pathlib import Path
from statistics import mean
from compact_mlff.study.storage import read, write
from compact_mlff.data.split import sha256


def verify(root):
    fitdir = root / "fits"
    mddir = root / "matched"
    phys = read(root / "component_audit.json")
    records = read(fitdir / "fits.json")
    md = read(mddir / "complete.json")
    protocol = read(mddir / "protocol.json")
    config = read(fitdir / "protocol.json")
    if protocol["fits"] != records or len(records) != 8 or len(md) != 16:
        raise ValueError("Incomplete study")
    runs = {}
    for name, digest in records.items():
        fit = read(fitdir / name / "fit.json", digest)
        if (
            fit["model"] != sha256(fitdir / name / "model.pt")
            or len(fit["history"]) != config["epochs"]
        ):
            raise ValueError("Stale model")
        valid = read(mddir / name / "validation.json")
        if max(valid["cache_energy_error"], valid["cache_force_error"]) >= 1e-8:
            raise ValueError("Mismatch")
        trajectories = {}
        for i in ["0", "7"]:
            key = f"{name}/{i}/result.json"
            record = read(mddir / key, md[key])
            if record["failure"] is None and record["steps"] != protocol["steps"]:
                raise ValueError("Early exit")
            trajectories[i] = record
        runs[name] = dict(
            fit=fit, direct=valid, components=phys[name], nve=trajectories
        )
    return runs


def tables(runs):
    yield "## Validation results by seed"
    yield ""
    yield "| Model | Seed | Parameters | Energy RMSE (meV/atom) | Force RMSE (eV/Å) | D3 RMSE (meV/atom) | Centered D3 RMSE (meV/atom) |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    names = [
        f"{k}-{s}" for k in ("wide", "slim", "joint", "guided") for s in (37123, 37124)
    ]
    for name in names:
        k, s = name.split("-")
        f = runs[name]["fit"]
        d3 = (
            f"{f['d3_meV_atom']:.2f} | {runs[name]['components']['d3_centered_rmse']:.2f}"
            if "d3_meV_atom" in f
            else "— | —"
        )
        yield f"| {k} | {s} | {f['parameters']} | {f['energy_meV_atom']:.2f} | {f['force_eV_A']:.4f} | {d3} |"
    yield ""
    yield "## NVE outcomes"
    yield ""
    yield "Each entry gives the step of the first failed check or completion at 2,000 steps. Temperature is sampled every 100 steps. The reported peak is over those samples, excluding any incomplete final block."
    yield ""
    yield "| Model | Start 1293 | Peak K | Start 1237 | Peak K |"
    yield "|---|---|---:|---|---:|"
    for name in names:
        row = [name]
        for record in runs[name]["nve"].values():
            reason = record["failure"]
            status = (
                "complete"
                if not reason
                else ("O–H limit" if "envelope failed" in reason else "assignment")
            )
            peak = max([s[1] for s in record["samples"]], default=None)
            row.extend(
                [f"{record['steps']} ({status})", f"{peak:.0f}" if peak else "—"]
            )
        yield "| " + " | ".join(row) + " |"


if __name__ == "__main__":
    rows = verify(Path("runs"))
    write(Path("evidence/training/outcomes.json"), rows)
    print("\n".join(tables(rows)))
    for key in ["energy_meV_atom", "force_eV_A", "d3_meV_atom", "d3_force"]:
        for name in ["wide", "slim", "joint", "guided"]:
            values = [
                v["fit"][key]
                for k, v in rows.items()
                if k.startswith(name) and key in v["fit"]
            ]
            if values:
                print(key, name, mean(values))
