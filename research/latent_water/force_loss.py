"""Rotation-invariant per-frame force loss with fractional upper-tail emphasis."""

import math


def force_loss(residual, weight=0.0, fraction=0.05):
    """Blend ordinary component MSE with the worst ceil(fraction*N) atom MSEs.

    Each frame has one row per atom and three Cartesian components. Selection
    uses squared vector norms, so an axis rotation cannot alter membership.
    """
    if residual.ndim != 2 or residual.shape[1] != 3 or residual.shape[0] == 0:
        raise ValueError("Expected nonempty [atoms, 3] residuals")
    if not 0 <= weight <= 1 or not 0 < fraction <= 1:
        raise ValueError("Invalid tail weight or fraction")
    square = residual.square()
    if weight == 0 or fraction == 1:
        return square.mean()
    k = math.ceil(len(residual) * fraction)
    tail = square.mean(1).topk(k, sorted=False).values.mean()
    return (1 - weight) * square.mean() + weight * tail
