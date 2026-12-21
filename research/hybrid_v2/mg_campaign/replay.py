"""Verify the local evidence and recompute the headline static errors with NumPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(root, name):
    return json.loads((root / name).read_text())


def recompute(error, rows):
    forces = error[:, 1:].reshape(len(rows), 96, 3)
    norms = np.linalg.norm(forces, axis=-1)
    signed = np.array(
        [
            0.5 * (f[r["pair"][1]] - f[r["pair"][0]]) @ r["radial"]
            for f, r in zip(forces, rows)
        ]
    )
    result = {}
    for j, name in enumerate(("ordinary", "targeted")):
        s = slice(j, None, 2)
        result[name] = {
            "force_rmse": np.sqrt(np.mean(forces[s] ** 2)),
            "max": norms[s].max(),
            "energy_meV_atom": 1000 * np.sqrt(np.mean(error[s, 0] ** 2)) / 96,
            "pair_rmse": np.sqrt(np.mean(signed[s] ** 2)),
            **{f"p{p}": np.percentile(norms[s], p) for p in (75, 95, 99)},
        }
    result["pair_change_rmse"] = np.sqrt(np.mean((signed[1::2] - signed[::2]) ** 2))
    return result


def run(root):
    manifest = load(root, "manifest.json")
    files = manifest["files"]
    for name, expected in manifest["sources"].items():
        src = root.parent / name
        if not src.is_file() or src.is_symlink() or digest(src) != expected:
            raise ValueError(f"Source changed {name}")
    actual = {
        str(p.relative_to(root)): digest(p)
        for p in root.rglob("*")
        if p.is_file() and p != root / "manifest.json"
    }
    if actual != files:
        raise ValueError("Evidence changed")
    f = load(root, "freeze.json")
    if (
        f["training"] != files["training.json"]
        or f["results"] != files["fits/results.json"]
    ):
        raise ValueError("Fit mismatch")
    if load(root, "evaluation.json")["freeze"] != files["freeze.json"]:
        raise ValueError("Evaluation mismatch")
    for stage in ("training", "evaluation"):
        dev = stage == "training"
        document = load(root, stage + ".json")
        rows = document["rows"]
        labels = load(root, stage + "/labels.json")
        if labels["manifest"] != files[stage + ".json"] or len(rows) != (
            16 if dev else 24
        ):
            raise ValueError("Batch mismatch")
        reports = (
            load(root, "fits/results.json")
            if dev
            else load(root, "independent.json")["results"]
        )
        y = np.asarray(labels["values"])
        for k, h in f["models"].items():
            if files[f"fits/{k}/4.json"] != h:
                raise ValueError(k)
            if dev:
                for i, fold in enumerate(reports[k]["folds"]):
                    if files[f"fits/{k}/{i}.json"] != fold["model"] or any(
                        r["seed"] in fold["held"]
                        for r in rows
                        if r["id"] in fold["added"]
                    ):
                        raise ValueError("Fold mismatch")
                pred = load(root, f"fits/{k}/oof.json")["predictions"]
            else:
                pred = load(root, f"predictions/{k}.json")["values"]
            v = np.asarray(pred)
            if v.shape != y.shape or not np.isfinite(v - y).all():
                raise ValueError(k)
            metrics = recompute(v - y, rows)
            for label in ("ordinary", "targeted"):
                for name, value in metrics[label].items():
                    np.testing.assert_allclose(
                        value, reports[k][label][name], rtol=0, atol=1e-10
                    )
            np.testing.assert_allclose(
                metrics["pair_change_rmse"],
                reports[k]["pair_change_rmse"],
                rtol=0,
                atol=1e-10,
            )
            if k in (f["primary"], f["reference"]):
                print(
                    stage,
                    k,
                    "routine RMSE",
                    metrics["ordinary"]["force_rmse"],
                    "stress max",
                    metrics["targeted"]["max"],
                )
    tag = manifest["tag"]
    base = f"scaling/{tag}/2000steps"
    audit = load(root, base + "/audit.json")["results"]
    for n in [64, 128, 256, 512, 1024]:
        row = audit[str(n)]
        for arm in ("hybrid", "mixed", "coarse", "mpa"):
            key = f"{base}/{arm}/{n}/result.json"
            run = load(root, key)
            if (
                files[key] != row[arm]["sha"]
                or run["identity"]["input"] != files[f"{base}/hybrid/{n}/input.data"]
                or run["identity"]["gpu"] != row["hybrid"]["identity"]["gpu"]
                or len(run["blocks"]) != 20
                or run["steps"] != 2000
                or not run["passed"]
            ):
                raise ValueError("Unmatched benchmark")
            times = sum(b["seconds"] for b in run["blocks"]) / 2
            np.testing.assert_allclose(times, row[arm]["ms_step"], atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                row["mpa"]["ms_step"] / times, row["speedup"][arm], rtol=0, atol=1e-9
            )
            if (
                max(b["peak"] for b in run["blocks"]) > 2
                or min(b["min_A"] for b in run["blocks"]) < 1.4
            ):
                raise ValueError("Failed numerical gate")
        print(n, "formula units, MACE / coarse", round(row["speedup"]["coarse"], 2))
    for name in ("1024", "mpa32-1024"):
        run = load(root, f"native/{tag}/{name}/result.json")
        original = run.get("identity", run)
        if (
            original["input"] != files[f"{base}/hybrid/1024/input.data"]
            or len(run["blocks"]) != 40
        ):
            raise ValueError("Unmatched native transfer")
        for j, label in enumerate(("python", "native")):
            samples = [
                b["seconds"]
                for i, b in enumerate(run["blocks"])
                if (i % 4 in (1, 2)) == bool(j)
            ]
            np.testing.assert_allclose(
                sum(samples) / 2, run["metrics"][label]["ms_step"], atol=1e-8, rtol=0
            )
        print(name, "C++ ms/step", run["metrics"]["native"]["ms_step"])
    liquid = load(root, "liquid/summary.json")
    for k, h in liquid["hashes"].items():
        src = f"liquid/{k}/result.json"
        data = load(root, src)
        if (
            files[src] != h
            or data["input"] != files[f"liquid/input-{data['seed']}.data"]
            or data["steps"] != 12000
        ):
            raise ValueError("Changed trajectory")
    print(len(files), "files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).with_name("evidence")
    )
    run(parser.parse_args().directory)
