"""Cheap, deterministic geometry selection for screened inorganic training melts."""

import numpy as np
from liquid import material_paths, trajectory
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from stages_qe import INDEX, STUDY
from transfer_data import descriptor

from .salts_v2 import HERE, RUNS, read, sha256, write

SYSTEMS = ("licl-075", "licl-100", "mgcl2")
OUT = RUNS / "hybrid_v2/generation"


def features(x, L, z):
    v = x[None, :, :] - x[:, None, :]
    v -= L * np.rint(v / L)
    d = np.linalg.norm(v, axis=-1)
    np.fill_diagonal(d, np.inf)
    if d.min() < 1.35 or not np.isfinite(x).all():
        raise ValueError("Invalid distances")
    u = v / d[:, :, None]
    blocks = []
    for kind in np.unique(z):
        mask = z == kind
        r = d[:, mask]
        w = np.exp(
            -(((r[:, :, None] - np.array([1.9, 2.35, 2.85, 3.45, 4.2])) / 0.4) ** 2)
        )
        a = u[:, mask]
        p = np.einsum("ijk,ijl->ikl", w, a)
        q = np.einsum("ijk,ijl,ijm->iklm", w, a, a)
        density = w.sum(1)
        q -= density[:, :, None, None] * np.eye(3) / 3
        blocks.extend(
            [
                density,
                np.linalg.norm(p, axis=-1),
                np.linalg.norm(q, axis=(-2, -1)),
                (1 / (1 + (r / 3.1) ** 12)).sum(1, keepdims=True),
            ]
        )
    return np.concatenate(blocks, axis=1)


def pool(name, role):
    if name not in SYSTEMS:
        raise ValueError("Development systems only")
    seed = {"train": 9400, "validation": 9500}[role] + INDEX[name]
    mat, a, rows, source = trajectory(name, seed)
    screen = material_paths(name, seed)[1] / "screen.json"
    rec = read(screen)
    if (
        mat.split != "pool"
        or not rec["passed"]
        or rec["source"] != source
        or not np.allclose(a.cell.array, np.eye(3) * a.cell[0, 0])
    ):
        raise ValueError("Unscreened trajectory")
    rows = rows[200:]
    xyz = np.array([r["x"] for r in rows])
    return a, xyz, np.array([r["step"] for r in rows]), sha256(screen)


def embed(a, xyz, scale=None):
    f = np.stack([features(x, a.cell[0, 0], a.numbers) for x in xyz])
    blocks = {s: f[:, a.symbols == s] for s in sorted(set(a.get_chemical_symbols()))}
    if scale is None:
        scale = {s: b.std(axis=(0, 1)).clip(0.05) for s, b in blocks.items()}
    return {s: b / scale[s] / np.sqrt(b.shape[-1]) for s, b in blocks.items()}, scale


def nearest(b, ref):
    return cKDTree(ref.reshape(-1, ref.shape[-1])).query(b)[0]


def pick(t, anchors, blocks, count, whole=None):
    chosen = list(anchors)
    d = {s: nearest(b, b[chosen]) for s, b in blocks.items()}
    for k in range(count):
        eligible = ((t < 15000) if k % 2 == 0 else (t >= 15000)) & (
            np.abs(t[:, None] - t[chosen]).min(1) >= 500
        )
        if not eligible.any():
            raise ValueError("Insufficient separated frames")
        if whole is None:
            score = np.mean(
                [
                    0.5
                    * (
                        x.mean(1)
                        + np.sort(x, axis=1)[
                            :, -max(1, int(np.ceil(x.shape[1] * 0.05))) :
                        ].mean(1)
                    )
                    for x in d.values()
                ],
                axis=0,
            )
        else:
            score = cdist(whole, whole[chosen]).min(1)
        idx = int(np.argmax(np.where(eligible, score, -np.inf)))
        chosen.append(idx)
        if whole is None:
            for s, b in blocks.items():
                d[s] = np.minimum(d[s], nearest(b, b[idx]))
    return chosen


def stress(parent, metal):
    d = parent.get_all_distances(mic=True)
    i, j = np.unravel_index(
        np.where(
            (parent.numbers[:, None] == metal) & (parent.numbers[None, :] == 17),
            d,
            np.inf,
        ).argmin(),
        d.shape,
    )
    if not np.isfinite(d[i, j]):
        raise ValueError("Missing contact")
    v = parent.get_distance(i, j, mic=True, vector=True)
    mask = ~np.eye(len(parent), dtype=bool)
    mask[i, j] = mask[j, i] = False
    for fraction in (0.05, 0.035, 0.02):
        b = parent.copy()
        b.positions[i] += v * fraction / 2
        b.positions[j] -= v * fraction / 2
        new = b.get_all_distances(mic=True)
        if new[i, j] >= 1.5 and np.all(new[mask] >= np.maximum(1.4, 0.97 * d[mask])):
            b.info.update(
                variant="compressed",
                site=int(i),
                neighbor=int(j),
                before_A=float(d[i, j]),
                after_A=float(new[i, j]),
            )
            return b
    raise ValueError("Unsafe compression")


def select(name):
    a, xyz, t, digest = pool(name, "train")
    seed = 9400 + INDEX[name]
    prior = read(STUDY / name / "train/selection.json")
    if (
        prior["screen"] != digest
        or prior["seed"] != seed
        or len(set(prior["steps"])) != 8
        or prior["steps"][:2] != [12500, 17500]
    ):
        raise ValueError("Changed anchors")
    old = [int(np.flatnonzero(t == k).item()) for k in prior["steps"]]
    blocks, scale = embed(a, xyz)
    whole = np.array([descriptor(x, a.cell[0, 0], a.numbers) for x in xyz])
    whole = (whole - whole.mean(0)) / whole.std(0).clip(0.02)
    index = {
        "existing": old,
        "global": pick(t, old, blocks, 4, whole),
        "local": pick(t, old, blocks, 4),
    }
    small = pick(t[old], [0, 1], {s: b[old] for s, b in blocks.items()}, 2)
    result = {
        "screen": digest,
        "seed": seed,
        "steps": {k: t[v].tolist() for k, v in index.items()},
        "half": {"global": t[old[:4]].tolist(), "local": t[old][small].tolist()},
    }
    frames = []
    for idx in sorted(set(index["global"][8:] + index["local"][8:])):
        parent = a.copy()
        parent.positions[:] = xyz[idx]
        parent.wrap()
        parent.info = {
            "system": name,
            "group_id": seed,
            "role": "train_candidate",
            "parent": f"{name}-{seed}-{t[idx]}",
            "step": int(t[idx]),
            "variant": "natural",
            "local_pick": idx in index["local"],
            "global_pick": idx in index["global"],
        }
        parent.arrays.pop("fragment", None)
        frames.append(parent)
        if idx in index["local"]:
            frames.append(stress(parent, 12 if name == "mgcl2" else 3))
    return result, frames, (a, blocks, scale, index)


def run():
    selections = {}
    candidates = []
    state = {}
    for name in SYSTEMS:
        selections[name], frames, state[name] = select(name)
        candidates.extend(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "candidates.extxyz"
    import io

    from ase.io import write as export

    buf = io.StringIO()
    export(buf, candidates, format="extxyz")
    if path.exists() and path.read_text() != buf.getvalue():
        raise ValueError("Changed candidate file")
    if not path.exists():
        path.write_text(buf.getvalue())
    write(
        OUT / "selection.json",
        {
            "source": sha256(__file__),
            "protocol": sha256(HERE / "GENERATION.md"),
            "candidates": sha256(path),
            "systems": selections,
        },
    )
    metrics = {}
    for name, (a, blocks, scale, index) in state.items():
        b, xyz, _, digest = pool(name, "validation")
        if not np.array_equal(a.numbers, b.numbers):
            raise ValueError("Species order")
        valid, _ = embed(b, xyz, scale)
        metrics[name] = {"screen": digest}
        for key, ids in index.items():
            metrics[name][key] = {}
            for s, v in valid.items():
                d = nearest(v, blocks[s][ids])
                metrics[name][key][s] = {
                    "mean": float(d.mean()),
                    "p95": float(np.percentile(d, 95)),
                    "max": float(d.max()),
                }
    write(
        OUT / "coverage.json",
        {"selection": sha256(OUT / "selection.json"), "metrics": metrics},
    )
    print(len(candidates), "unlabeled structures")


if __name__ == "__main__":
    run()
