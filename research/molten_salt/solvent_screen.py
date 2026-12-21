"""Trajectory integrity, H-bond persistence, and early molecular mobility checks."""

import sys

import numpy as np

from liquid import material_paths, trajectory
from salt_common import write
from salts import MATERIALS
from solvent import source


def persist(sets):
    # Intermittent survival of an identity at specified lags. Rebinding is allowed.
    out = {}
    for k in (1, 4, 20, 40, 80):
        denom = sum(len(s) for s in sets[:-k])
        if denom:
            out[str(25 * k)] = (
                sum(len(s & t) for s, t in zip(sets[:-k], sets[k:], strict=True))
                / denom
            )
    return out


def centers(top, x):
    # Packmol writes contiguous fragments, ASE Langevin positions stay unwrapped.
    # Avoid minimum-image aliasing for vectors longer than half the box.
    if np.max(np.linalg.norm(x[top.i] - x[top.j], axis=1)) >= top.L / 2:
        raise ValueError("Expected contiguous molecules")
    return np.stack(
        [np.average(x[ids], weights=top.mass[ids], axis=0) for ids in top.fragments]
    )


def block(top, rows):
    pos = np.asarray([r["x"] for r in rows])
    start = centers(top, pos[0])
    u = centers(top, pos[-1]) - start
    mass = np.bincount(top.f, weights=top.mass)
    u -= np.average(u, weights=mass, axis=0)
    disp = {
        str(q): float(np.mean((u[top.q == q] ** 2).sum(1))) for q in np.unique(top.q)
    }
    sites = [set(map(tuple, r["motifs"]["hb"])) for r in rows]
    torsion = np.array([r["motifs"]["torsions"] for r in rows])
    shells = []
    pair = []
    for x in pos:
        d = top.check(x)
        shells.append((d[np.ix_(*top.ions)] < 3.5).sum() / top.ions[0].sum())
        ids = np.where(top.ions[1])[0]
        pair.append(top.f[ids[d[np.ix_(*top.ions)].argmin(1)]])
    return {
        "fragment_msd_A2": disp,
        "temperature_K": float(np.mean([r["T"] for r in rows])),
        "contacts_3.5A_per_cation_atom": float(np.mean(shells)),
        "anion_exchange_per_cation_atom": float(np.mean(np.array(pair[0]) != pair[-1])),
        "hb_frames": sum(bool(s) for s in sites),
        "hb_identities": len(set.union(*sites)),
        "hb_intermittent_fs": persist(sites),
        "torsion_hist_30deg": np.histogram(torsion, np.arange(0, 361, 30))[0].tolist(),
        "torsion_cosine_memory": float(
            np.cos(np.deg2rad(torsion[-1] - torsion[0])).mean()
        ),
        "E_eV_atom": float(np.mean([r["E"] for r in rows]) / len(top.z)),
    }


def screen(name, seed):
    mat, _, rows, files = trajectory(name, seed)
    _, _, _, top = source(name, seed)
    blocks = [block(top, rows[k : k + 200]) for k in (400, 600)]
    ok = all(
        abs(b["temperature_K"] / mat.temperature - 1) < 0.15
        and min(b["fragment_msd_A2"].values()) > 0.1
        and (mat.stage != 5 or b["hb_identities"] >= 3)
        for b in blocks
    )
    ok = ok and abs(blocks[0]["E_eV_atom"] - blocks[1]["E_eV_atom"]) < 0.01
    record = {
        "name": name,
        "seed": seed,
        "passed": ok,
        "source": files,
        "blocks": blocks,
    }
    write(material_paths(name, seed)[1] / "screen.json", record)
    print(name, seed, ok, blocks)
    return ok


if __name__ == "__main__":
    for name in sys.argv[2:]:
        index = next(i for i, m in enumerate(MATERIALS) if m.name == name)
        for k in (9400, 9500):
            if not screen(name, k + index):
                raise ValueError("Molecular screening failed")
