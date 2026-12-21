"""Locate the worst out-of-fold errors in the development training pool."""

from pathlib import Path

import numpy as np

from compact_mlff.study.storage import read, write

from ..curve_data import train

HERE = Path(__file__).resolve().parent


def diagnose():
    models = read(HERE / "results.json")["models"]
    baseline, trial = [models[m]["worst"] for m in ("three", "coupled8")]
    if baseline[0] != trial[0]:
        raise ValueError("Different worst cases")
    data = train("mgcl2")
    minima = []
    for a in data:
        d = a.get_all_distances(mic=True)
        mask = (a.numbers[:, None] == 12) & (a.numbers[None, :] == 17)
        i, j = np.unravel_index(np.where(mask, d, np.inf).argmin(), d.shape)
        minima.append((float(d[i, j]), a.info["config_id"], int(i), int(j)))
    minima.sort()
    _, key, i, j = minima[0]
    if key != baseline[0] or [i, j] != [trial[1], baseline[1]]:
        raise ValueError("Different shortest contact")
    pair = []
    for a in data:
        if a.info["config_id"].rsplit("-", 1)[0] == key.rsplit("-", 1)[0]:
            pair.append(
                {
                    "id": a.info["config_id"],
                    "distance_A": float(a.get_distance(i, j, mic=True)),
                    "force_magnitudes": np.linalg.norm(
                        a.get_forces()[[i, j]], axis=1
                    ).tolist(),
                    "response_site": int(a.info["site"]),
                }
            )
    write(HERE / "contact.json", {"shortest_four": minima[:4], "pair": pair})


if __name__ == "__main__":
    diagnose()
