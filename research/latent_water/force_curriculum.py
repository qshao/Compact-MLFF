"""Budget-neutral replay of large-force, geometrically diverse training frames."""

import hashlib
import math

import numpy as np


def signature(row):
    x, c, z, i, j, shift = (t.detach().cpu().numpy() for t in row[:6])
    forces = row[8].detach().cpu().numpy()
    f2 = np.einsum("ij,ij->i", forces, forces)
    if forces.shape != (len(z), 3) or not np.isfinite(f2).all():
        raise ValueError("Invalid force labels")
    # Select the top five percent by squared reference norm and include ties
    # in the geometric fingerprint to avoid dependence on atom ordering.
    k = math.ceil(0.05 * len(z))
    top = np.partition(f2, -k)[-k:]
    active = f2 >= top.min()
    r = np.linalg.norm(x[j] - x[i] + shift @ c, axis=1)
    # Padded edges have lengths beyond the 4 Å cutoff.
    keep = active[i] & (r < 4)
    lengths = r[keep]
    # Separate central and neighboring species, retaining short contacts.
    channels = 2 * z[i[keep]] + z[j[keep]]
    centers = np.linspace(0.6, 3.8, 17)
    density = np.zeros((4, len(centers)))
    weights = np.exp(-(((lengths[:, None] - centers) / 0.21) ** 2))
    weights *= (1 - (lengths[:, None] / 4) ** 2) ** 2
    np.add.at(density, channels, weights)
    return float(np.sqrt(top.mean())), density.ravel() / active.sum()


class Curriculum:
    def __init__(self, magnitudes, features):
        scores = np.asarray(magnitudes, dtype=float)
        features = np.asarray(features, dtype=float)
        self.n = len(scores)
        if (
            scores.ndim != 1
            or features.ndim != 2
            or len(features) != self.n
            or self.n < 4
            or not np.isfinite(scores).all()
            or not np.isfinite(features).all()
            or (scores < 0).any()
        ):
            raise ValueError("Invalid training signatures")
        self.threshold = float(np.percentile(scores, 75))
        self.pool = np.flatnonzero(scores >= self.threshold)
        # Local novelty among high-force frames from the 8th nearest neighbor.
        # Use bounded density corrections to limit the influence of isolated outliers.
        x = features[self.pool]
        squared = np.maximum(
            (x * x).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2 * x @ x.T, 0
        )
        rank = min(8, len(x) - 1)
        radius = np.sqrt(np.partition(squared, rank, axis=1)[:, rank])
        scale = max(float(np.median(radius)), 1e-8)
        novelty = np.clip(radius / scale, 0.5, 2)
        self.probabilities = novelty / novelty.sum()
        self.digest = hashlib.sha256(scores.tobytes() + features.tobytes()).hexdigest()

    def order(self, seed, epoch, epochs):
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(self.n)
        if epoch % 4 == 0 or epoch >= epochs - 4:
            return order
        count = int(0.15 * self.n)
        extra = rng.choice(self.pool, count, replace=False, p=self.probabilities)
        return rng.permutation(np.concatenate([order[count:], extra]))

    def report(self, seed, epochs):
        orders = np.array([self.order(seed, e, epochs) for e in range(epochs)])
        visits = np.bincount(orders.ravel(), minlength=self.n)
        return {
            "digest": self.digest,
            "threshold": self.threshold,
            "pool": self.pool.tolist(),
            "visits": visits.tolist(),
            "high_force_fraction": float(visits[self.pool].sum() / visits.sum()),
            "order_sha256": hashlib.sha256(orders.tobytes()).hexdigest(),
        }


def from_training(rows, ids, expected):
    if (
        list(ids) != list(expected)
        or len(rows) != len(expected)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Use only the ordered canonical training frames")
    scores, features = zip(*(signature(row) for row in rows))
    return Curriculum(scores, features)
