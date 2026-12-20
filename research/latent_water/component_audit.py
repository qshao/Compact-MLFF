"""Distinguish mean offsets from geometry-dependent dispersion error."""

from pathlib import Path
import torch

from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import load_calculator
from compact_mlff.study.storage import read, write
from train_study import dataset, score


def audit(fits, cache):
    sets, offset, _ = dataset(cache, "cpu")
    out = {}
    for name, digest in sorted(read(fits / "fits.json").items()):
        f = read(fits / name / "fit.json", digest)
        path = fits / name / "model.pt"
        if sha256(path) != f["model"]:
            raise ValueError("Changed weights")
        calc = load_calculator(path)
        e, forces, *aux = score(calc.model, sets["valid"])
        err = 1000 * (e + calc.offset - offset)
        if (
            abs(float(forces.square().mean().sqrt()) - f["force_eV_A"]) > 1.0e-8
            or abs(float(err.square().mean().sqrt()) - f["energy_meV_atom"]) > 1.0e-8
        ):
            raise ValueError("CPU and GPU disagree")
        record = dict(
            energy_errors_meV_atom=err.tolist(),
            total_centered_rmse=float(err.std(correction=0)),
        )
        if aux:
            target = (
                torch.stack([r[-2] for r in sets["valid"]])
                * 1000
                / len(sets["valid"][0][0])
            )
            prediction = target + 1000 * aux[0]
            delta = prediction - target
            record.update(
                target=target.tolist(),
                prediction=prediction.tolist(),
                d3_centered_rmse=float(delta.std(correction=0)),
                d3_bias=float(delta.mean()),
                d3_target_std=float(target.std(correction=0)),
                d3_corr=float(torch.corrcoef(torch.stack([target, prediction]))[0, 1]),
            )
        out[name] = record
    return out


if __name__ == "__main__":
    write(
        Path("runs/component_audit.json"),
        audit(Path("runs/fits"), Path("runs/responses")),
    )
