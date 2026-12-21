"""NaCl structural diagnostics. Sampled positions must be orthorhombic."""

import numpy as np

from salt_common import BRANCHES, OUT, crystal, write
from selection import pool


def rdf(frames, cell, numbers, dr=0.1):
    lengths = np.diag(cell)
    if not np.allclose(cell, np.diag(lengths)):
        raise ValueError("Orthorhombic box required")
    bins = np.arange(0, min(6.0, min(lengths) / 2) + 1e-8, dr)
    volume = np.prod(lengths)
    shell = 4 * np.pi * np.diff(bins**3) / 3
    out = {"r": ((bins[1:] + bins[:-1]) / 2).tolist()}
    for a, b in ((11, 11), (11, 17), (17, 17)):
        i = np.where(numbers == a)[0]
        j = np.where(numbers == b)[0]
        mask = i[:, None] != j[None, :]
        counts = []
        for x in frames:
            dx = (x[i, None] - x[None, j])[mask]
            dx -= np.rint(dx / lengths) * lengths
            counts.append(np.histogram(np.linalg.norm(dx, axis=1), bins)[0])
        h = np.asarray(counts).mean(0)
        g = h * volume / (mask.sum() * shell)
        out[f"{a}-{b}"] = {
            "g": g.tolist(),
            "peak_A": float(out["r"][np.argmax(g)]),
            "coord_3.5": float(h[bins[1:] <= 3.5001].sum() / len(i)),
        }
    return out


def summarize():
    result = {}
    for seed in BRANCHES:
        rows = list(pool(seed).values())
        blocks = []
        for start in range(0, 200, 50):
            group = rows[start : start + 50]
            x = np.array([r["x"] for r in group])
            l = group[0]["length"]
            blocks.append(
                {
                    "rdf": rdf(x, np.eye(3) * l, crystal().numbers),
                    "T": float(np.mean([r["T"] for r in group])),
                    "E_atom": float(np.mean([r["E"] for r in group]) / 64),
                }
            )
        result[str(seed)] = blocks
    write(OUT / "branch_blocks.json", result)
    return result


if __name__ == "__main__":
    summarize()
