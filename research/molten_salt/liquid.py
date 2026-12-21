"""Screen later inorganic melts on independent production blocks before DFT."""

import sys

import numpy as np
from ase.io import read as load

from salt_common import OUT, read, sha256, write
from salts import MATERIALS

INPUT = OUT.parent / "inputs-003"
TRIAL = OUT.parent / "sampling-001"


def material_paths(name, seed):
    mat = next(m for m in MATERIALS if m.name == name)
    start = 8300
    trial = TRIAL
    if mat.stage >= 5:
        trial = OUT.parent / "molecular-001"
        if seed >= 9500:
            start = 8400
            if name == "emim-tfsi":
                start = 8600
                trial = OUT.parent / "molecular-002"
    if name == "bmim-tfsi":
        start = 8700 if seed < 9500 else 8800
        trial = OUT.parent / "reserved-pair"
    return INPUT / name / str(start + mat.stage), trial / name / str(seed)


def trajectory(name, seed):
    mat = next(m for m in MATERIALS if m.name == name)
    count = 40000 if mat.stage >= 5 else 20000
    src, folder = material_paths(name, seed)
    protocol = read(folder / "protocol.json")
    if (
        protocol["seed"] != seed
        or protocol["source"] != read(src / "manifest.json")
        or sha256(src / "cell.extxyz") != protocol["source"]["geometry_sha256"]
        or read(folder / "state.json")["step"] < count
    ):
        raise ValueError("Incomplete or changed trajectory")
    chunks = [folder / f"chunk-{k:05d}.json" for k in range(500, count + 1, 500)]
    rows = [r for f in chunks for r in read(f)]
    if [r["step"] for r in rows] != list(range(50, count + 1, 50)):
        raise ValueError("Sampling interval")
    a = load(src / "cell.extxyz")
    if any(abs(r["length"] - a.cell[0, 0]) > 1e-7 for r in rows):
        raise ValueError("Cell changed")
    for k in ["x", "T", "E", "F"]:
        if not np.isfinite([r[k] for r in rows]).all():
            raise ValueError("Nonfinite trajectory")
    return (
        mat,
        a,
        rows,
        {p.name: sha256(p) for p in [folder / "protocol.json", *chunks]},
    )


def distances(x, L):
    d = x[..., None, :, :] - x[..., :, None, :]
    return np.linalg.norm(d - L * np.rint(d / L), axis=-1)


def block(a, rows):
    x = np.array([r["x"] for r in rows])
    L = a.cell[0, 0]
    d = distances(x, L)
    cl = a.numbers == 17
    np.fill_diagonal(d[0], np.inf)
    d[:, np.arange(len(a)), np.arange(len(a))] = np.inf
    pair = d[:, ~cl][:, :, cl]
    nearest = pair.argmin(-1)
    u = x[-1] - x[0]
    u -= np.average(u, axis=0, weights=a.get_masses())
    z = np.array(a.get_chemical_symbols())
    out = {
        "T_K": float(np.mean([r["T"] for r in rows])),
        "order": float(abs(np.exp(8j * np.pi * x[:, ~cl] / L).mean(1)).mean()),
        "exchange": float((nearest[0] != nearest[-1]).mean()),
        "min_A": float(d.min()),
        "msd_A2": {s: float((u[z == s] ** 2).sum(-1).mean()) for s in sorted(set(z))},
    }
    out["coordination"] = {}
    for s, r in [("Li", 2.95), ("K", 3.85), ("Mg", 3.15)]:
        if s in z:
            count = (d[:, z == s][:, :, cl] < r).sum(-1)
            out["coordination"][s] = {
                "cutoff_A": r,
                "hist": np.bincount(count.ravel()).tolist(),
                "mean": float(count.mean()),
            }
    if "Mg" in z:
        out["bridge_fraction"] = float(((pair < 3.15).sum(1) >= 2).mean())
    bins = np.linspace(0, L / 2, 61)
    out["edges_A"] = bins.tolist()
    out["rdf"] = {}
    for s in sorted(set(z)):
        for t in sorted(set(z)):
            if t < s:
                continue
            denom = (
                len(rows)
                * (z == s).sum()
                * ((z == t).sum() - int(t == s))
                * 4
                * np.pi
                * np.diff(bins**3)
                / (3 * L**3)
            )
            out["rdf"][s + "-" + t] = (
                np.histogram(d[:, z == s][:, :, z == t], bins)[0] / denom
            ).tolist()
    return out


def screen(name, seed):
    mat, a, rows, files = trajectory(name, seed)
    if mat.stage not in (3, 4):
        raise ValueError("Inorganic only")
    blocks = [block(a, rows[i : i + 100]) for i in (200, 300)]
    ok = all(
        abs(b["T_K"] / mat.temperature - 1) < 0.15
        and b["exchange"] > 0.35
        and b["order"] < 0.4
        and b["min_A"] > 1.35
        and min(b["msd_A2"].values()) > 2
        for b in blocks
    )
    report = {
        "name": name,
        "seed": seed,
        "passed": ok,
        "blocks": blocks,
        "source": files,
    }
    path = TRIAL / name / str(seed) / "screen.json"
    if path.exists():
        saved = read(path)
        # CPU and sampler NumPy builds differ by a few ulps in shell-volume
        # normalization. Preserve the original record. No gate depends on RDF.
        for raw, prior in zip(report["blocks"], saved["blocks"], strict=True):
            if raw["rdf"].keys() != prior["rdf"].keys():
                raise ValueError("RDF pairs changed")
            for pair, hist in raw["rdf"].items():
                np.testing.assert_allclose(hist, prior["rdf"][pair], rtol=0, atol=1e-13)
            raw["rdf"] = prior["rdf"]
    write(path, report)
    print(
        name,
        seed,
        ok,
        [
            {k: b[k] for k in ("order", "exchange", "msd_A2", "T_K", "min_A")}
            for b in blocks
        ],
    )
    return report


if __name__ == "__main__":
    for name in sys.argv[1:]:
        index = next(i for i, m in enumerate(MATERIALS) if m.name == name)
        screen(name, 9400 + index)
