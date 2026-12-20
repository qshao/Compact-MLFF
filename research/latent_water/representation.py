"""Training-only diagnostics and fixed-budget sampler."""

from hashlib import sha256

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def priorities(h, descriptors, species, errors):
    n, k = errors.shape
    frame = np.repeat(np.arange(n), k)
    z = species.ravel()
    hidden = h.reshape(n * k, -1)
    x = descriptors.reshape(n * k, -1)
    novelty = np.empty(n * k)
    contrast = np.empty_like(novelty)
    for s in np.unique(z):
        ids = np.flatnonzero(z == s)
        if len(np.unique(frame[ids])) < 2:
            raise ValueError("Insufficient independent frames for species")
        scale = x[ids].std(0).clip(min=0.01)
        for start in range(0, len(ids), 128):
            q = ids[start : start + 128]
            d = cdist(hidden[q], hidden[ids])
            d[frame[q, None] == frame[ids]] = np.inf
            near = ids[d.argmin(1)]
            novelty[q] = d.min(1)
            contrast[q] = np.linalg.norm((x[q] - x[near]) / scale, axis=1)

    def rank(a):
        return rankdata(a) / a.size

    score = rank(errors) * (rank(novelty) + rank(contrast) * (1 - rank(novelty)))
    if not np.isfinite(score).all():
        raise ValueError("Invalid representation")
    return score.reshape(n, k).mean(1)


class Replay:
    def __init__(self, ids, scores):
        self.ids = ids
        self.scores = scores

    def order(self, seed, epoch, epochs):
        rng = np.random.default_rng(seed + epoch)
        n = len(self.ids)
        order = rng.permutation(n)
        if 0 < epoch < epochs - 1:
            ranked = np.argsort(self.scores, kind="stable")
            take = n // 8
            remove = rng.choice(ranked[: n // 2], take, replace=False)
            order[np.isin(order, remove)] = rng.choice(
                ranked[-n // 4 :], take, replace=False
            )
        return order

    def report(self, seed, epochs):
        orders = np.stack([self.order(seed, i, epochs) for i in range(epochs)])
        return {
            "order_sha256": sha256(orders.astype("<i8").tobytes()).hexdigest(),
            "ids": self.ids,
            "scores": self.scores.tolist(),
            "visits": np.bincount(orders.ravel()).tolist(),
        }


def from_training(model, rows, ids, expected):
    from train_study import residuals

    if ids != expected or len(set(ids)) != len(rows) or len(ids) != len(rows):
        raise ValueError("Require complete ordered training split")
    if torch.count_nonzero(model.extra.weight):
        raise ValueError("Require unmodified baseline embedding")
    captured = {}

    def capture(name):
        def hook(_, args):
            captured[name] = args[0].detach()

        return hook

    hooks = [
        model.extra.register_forward_pre_hook(capture("new")),
        model.energy.register_forward_pre_hook(capture("old")),
    ]
    samples = []
    try:
        for row in rows:
            captured.clear()
            _, f = residuals(model, row, False, False)
            err, idx = f.norm(dim=1).topk(3)
            samples.append(
                (captured["old"][idx, :85], captured["new"][idx], row[2][idx], err)
            )
    finally:
        for hook in hooks:
            hook.remove()
    return Replay(
        ids, priorities(*(torch.stack(a).cpu().numpy() for a in zip(*samples)))
    )
