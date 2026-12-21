"""Smooth prediction of the expected force-error reduction from local refinement."""

from dataclasses import dataclass

import numpy as np
import torch


def features(model, g):
    """Invariant light-state and neighbor statistics for binary ionic environments."""
    x, cell, z, i, j, shift = g
    v = x[j] - x[i] + shift @ cell
    r = v.norm(dim=1)
    u = v / r[:, None]
    # Compact support before the shared 5.8 Å neighbor cutoff.
    t = ((5.7 - r) / 0.8).clamp(0, 1)
    taper = t**3 * (10 - 15 * t + 6 * t.square())
    centers = x.new_tensor([1.95, 2.35, 2.85, 3.55, 4.35, 5.05])
    widths = x.new_tensor([0.18, 0.28, 0.35, 0.45, 0.48, 0.5])
    bins = torch.exp(-((r[:, None] - centers) / widths).square()) * taper[:, None]
    same = (z[i] == z[j]).to(x)[:, None]
    radial = torch.cat((bins * same, bins * (1 - same)), 1)

    def pool(a):
        return x.new_zeros((len(x), *a.shape[1:])).index_add(0, i, a)

    moments = pool(radial[:, :, None] * u[:, None, :])
    state = torch.stack((model.qscore, model.pscore, model.mu.square().sum(1)), 1)
    base = torch.cat([state, pool(radial), moments.square().sum(2)], 1)
    return torch.cat([base, torch.log1p(10 * base)], 1)


def train_benefit(feat, groups, gain):
    """Species-specific ridge model of signed reduction in squared vector error."""
    x = np.asarray(feat, dtype=float)
    y = np.asarray(gain, dtype=float)
    z = np.asarray(groups)
    if (
        x.ndim != 3
        or y.shape != x.shape[:2]
        or z.shape != y.shape
        or set(np.unique(z)) != {0, 1}
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid routing data")
    coef = []
    bias = []
    for s in (0, 1):
        a, b = x[z == s], y[z == s]
        center = a.mean(0)
        scale = a.std(0).clip(min=0.01)
        b = np.clip(b, -0.05, 0.05)
        t = (a - center) / scale
        w = (
            np.linalg.solve(
                t.T @ t + 0.05 * len(t) * np.eye(t.shape[1]), t.T @ (b - b.mean())
            )
            / scale
        )
        coef.append(w.tolist())
        bias.append(float(b.mean() - center @ w))
    return {"coef": coef, "bias": bias}


def predict_gain(feat, z, reg):
    w = feat.new_tensor(reg["coef"])[z]
    return (w * feat).sum(-1) + feat.new_tensor(reg["bias"])[z]


def calibrate(scores, share):
    """Freeze a threshold from training scores. This controls mean use, not per-frame rank."""
    scores = np.asarray(scores, float)
    if not 0 < share < 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Invalid budget")
    return float(np.quantile(scores, 1 - share))


@dataclass(frozen=True)
class Switch:
    score: torch.Tensor
    threshold: float
    width: float
    hardness: float = 8.0

    def weights(self, unused):
        if (
            self.score.shape != unused.shape
            or not np.isfinite([self.threshold, self.width]).all()
            or self.width <= 0
            or not self.score.isfinite().all()
        ):
            raise ValueError("Invalid switch")
        t = ((self.score - self.threshold) / self.width).clamp(0, 1)
        return t**3 * (10 - 15 * t + 6 * t.square())


def refine(model, scores, route):
    policy = Switch(scores, route["threshold"], route["width"])
    e, _, _, gate, _ = model.solve(policy)
    return e - model.base, gate
