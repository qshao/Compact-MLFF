"""Liquid checks, local environment summaries and split-safe NaCl selection."""

import numpy as np

from salt_common import BRANCHES, OUT, crystal, read, write


def frame(row):
    a = crystal()
    a.set_cell(np.eye(3) * row["length"])
    a.positions[:] = row["x"]
    a.wrap()
    return a


def geometry(row):
    length = row["length"]
    x = np.asarray(row["x"])
    v = x[None, :, :] - x[:, None, :]
    v -= np.rint(v / length) * length
    d = np.linalg.norm(v, axis=2)
    np.fill_diagonal(d, np.inf)
    return v, d


def liquid(rows):
    a = crystal()
    like = a.numbers[:, None] == a.numbers[None, :]
    coords = np.array([row["x"] for row in rows])
    order = np.abs(np.exp(8j * np.pi * coords / rows[0]["length"]).mean(axis=1)).mean()
    dx = coords[-1] - coords[0]
    msd = np.mean(((dx - dx.mean(0)) ** 2).sum(1))
    mats = np.stack([geometry(r)[1] for r in rows])
    nearest = np.argmin(np.where(like, np.inf, mats), axis=2)
    exchange = np.mean(nearest[0] != nearest[-1])
    temp = np.mean([r["T"] for r in rows])
    return {
        "order": float(order),
        "msd": float(msd),
        "exchange": float(exchange),
        "min_A": float(mats.min()),
        "temperature": float(temp),
    }


def pool(seed, stop=20000):
    root = OUT / "md" / str(seed)
    results = []
    complete = read(root / "complete.json") if stop == 20000 else None
    for step in range(10500, stop + 1, 500):
        key = f"chunk-{step:05d}.json"
        results.extend(read(root / key, complete[key] if complete else None))
    if [r["step"] for r in results] != list(range(10050, stop + 1, 50)):
        raise ValueError("Incomplete trajectory")
    nve = read(root / "nve.json")
    stats = liquid(results)
    print(seed, stats, flush=True)
    if not (
        stats["msd"] > 3
        and stats["exchange"] > 0.3
        and stats["order"] < 0.4
        and stats["min_A"] > 1.45
        and abs(stats["temperature"] / BRANCHES[seed][0] - 1) < 0.2
        and max(map(abs, nve)) <= 2
    ):
        raise ValueError("Liquid gate failed")
    write(root / f"liquid-{stop}.json", stats)
    return {f"{seed}-{r['step']}": r for r in results}


def describe(row):
    v, d = geometry(row)
    u = v / d[:, :, None]
    radial = []
    z = crystal().numbers
    for elem in (11, 17):
        dist = d[:, z == elem]
        unit = u[:, z == elem, :]
        for center in (2.4, 3.0, 3.6, 4.2, 5.0, 5.6):
            weights = np.exp(-(((dist - center) / 0.42) ** 2))
            m = np.einsum("ij,ija->ia", weights, unit)
            t = np.einsum("ij,ija,ijb->iab", weights, unit, unit)
            radial.extend(
                [
                    weights.sum(1),
                    np.linalg.norm(m, axis=1),
                    np.linalg.norm(t, axis=(1, 2)),
                ]
            )
        radial.extend(np.sort(dist, axis=1)[:, :4].T)
    features = np.stack(radial, axis=1)
    return np.concatenate(
        [
            np.vstack(
                (
                    features[z == e].mean(0),
                    np.quantile(features[z == e], [0.05, 0.95], axis=0),
                )
            ).ravel()
            for e in (11, 17)
        ]
    )


def challenge(row, rng):
    frac = rng.uniform(0.98, 1.02) ** (1 / 3)
    x = np.asarray(row["x"]) * frac
    x += rng.normal(size=x.shape) * rng.uniform(0.03, 0.08)
    return {"step": row["step"], "length": row["length"] * frac, "x": x.tolist()}


def fingerprint(row):
    from hashlib import sha256

    z = crystal().numbers
    d = geometry(row)[1]
    i, j = np.triu_indices(len(z), 1)
    labels = z[i] + z[j]
    values = np.concatenate(
        [np.sort(d[i[labels == s], j[labels == s]]) for s in np.unique(labels)]
    )
    return sha256(values.round(5).astype("<f8").tobytes()).hexdigest()


def candidates():
    rng = np.random.default_rng(310)
    valid = pool(7404)
    seen = {fingerprint(row) for row in valid.values()}
    train = {}
    for seed in (7401, 7402, 7403):
        raw = pool(seed)
        low = min(geometry(r)[1].min() for r in raw.values())
        for idx, (key, row) in enumerate(raw.items()):
            options = [(key, row)]
            if idx % 5 == 0:
                extra = challenge(row, rng)
                if geometry(extra)[1].min() >= low * 0.96:
                    options.append((key + "-d", extra))
            for name, r in options:
                sig = fingerprint(r)
                if sig not in seen:
                    seen.add(sig)
                    train[name] = r
    return train, valid


def select(train, count, initial, errors=None):
    from scipy.spatial.distance import cdist

    keys = sorted(train)
    if len(set(initial)) != len(initial) or any(k.startswith("7404") for k in keys):
        raise ValueError("Unclean pool")
    if len(initial) > count or any(k not in train for k in initial):
        raise ValueError("Pilot mismatch")
    features = np.stack([describe(train[k]) for k in keys])
    norm = (features - features.mean(0)) / np.maximum(features.std(0), 0.02)
    dist = cdist(norm, norm) / np.sqrt(features.shape[1])
    chosen = [keys.index(k) for k in initial]
    nearest = dist[:, chosen].min(1)
    gain = 0.0
    if errors:
        refs = [keys.index(k) for k in errors]
        if not set(refs) <= set(chosen):
            raise ValueError("Invalid error source")
        err = np.array(list(errors.values()))
        proximity = np.exp(-(dist[:, refs] ** 2) / 2)
        gain = (
            0.45
            * (proximity @ (err - err.mean()) / max(err.std(), 1e-6))
            / proximity.sum(1).clip(min=0.01)
        )
    while len(chosen) < count:
        selected = [keys[i] for i in chosen]
        branch = min(
            ("7401", "7402", "7403"),
            key=lambda s: sum(k.startswith(s) for k in selected),
        )
        allow_d = errors is not None and sum(k.endswith("-d") for k in selected) < int(
            0.15 * count
        )

        def ok(k, branch=branch, allow_d=allow_d, selected=selected):
            return (
                k.startswith(branch)
                and (allow_d or not k.endswith("-d"))
                and all(
                    abs(int(k.split("-")[1]) - int(x.split("-")[1])) >= 250
                    for x in selected
                    if x.startswith(branch)
                )
            )

        score = np.where([ok(k) for k in keys], nearest + gain, -np.inf)
        if not np.isfinite(score.max()):
            raise ValueError("No independent selection")
        idx = int(score.argmax())
        chosen.append(idx)
        nearest = np.minimum(nearest, dist[:, idx])
    return [keys[i] for i in chosen]


def validation(valid, n):
    if any(not k.startswith("7404-") for k in valid):
        raise ValueError("Held-out branch required")
    keys = sorted(valid, key=lambda s: int(s.split("-")[1]))
    return [keys[i] for i in np.linspace(0, len(keys) - 1, n, dtype=int)]
