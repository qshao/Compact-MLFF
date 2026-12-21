"""Additional training-only species-pair extrapolation probe for local NaCl."""

import numpy as np
from ase.io import read as load

from nacl_package import PACKAGE, predict, retrieve
from salt_common import OUT, write


def scan(a, model, s, t):
    r = a.get_all_distances(mic=True)
    z = a.numbers
    mask = (z[:, None] == s) & (z[None, :] == t) & (r > 0)
    i, j = np.unravel_index(np.argmin(np.where(mask, r, np.inf)), r.shape)
    u = a.get_distance(i, j, vector=True, mic=True) / r[i, j]
    ref, _ = predict(a, model)
    results = []
    for distance in np.linspace(r[i, j], 1.45, 33):
        b = a.copy()
        b.positions[i] += 0.5 * (r[i, j] - distance) * u
        b.positions[j] -= 0.5 * (r[i, j] - distance) * u
        e, f = predict(b, model)
        results.append([float(distance), e - ref, float(0.5 * (f[j] - f[i]) @ u)])
    return results


if __name__ == "__main__":
    model = retrieve()
    train = load(PACKAGE / "train.extxyz", ":")
    group = {str(a.info["group_id"]): a for a in train if not a.info["challenge"]}
    out = {}
    for a in group.values():
        key = a.info["config_id"]
        out[key] = {}
        for s, t in ((11, 11), (11, 17), (17, 17)):
            rows = scan(a, model, s, t)
            out[key][f"{s}-{t}"] = rows
            print(
                key,
                s,
                t,
                "min projected force under 2 A",
                min(v for r, e, v in rows if r < 2),
                "energy at 1.45",
                rows[-1][1],
                flush=True,
            )
    write(OUT / "ms2/pair_scan.json", out)
