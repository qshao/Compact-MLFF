"""Grouped variable projection for energy/force fits with additive physical terms."""

import numpy as np
from scipy.linalg import solve
from scipy.optimize import LinearConstraint, minimize


def ridge_system(X, T, penalty):
    """Build a shared normalized ridge system, centering only energy rows."""
    if (
        X.ndim != 3
        or T.ndim != 3
        or X.shape[:2] != T.shape[:2]
        or not X.size
        or not T.size
        or not np.isfinite(X).all()
        or not np.isfinite(T).all()
        or X.shape[1] < 4
        or (X.shape[1] - 1) % 3
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Invalid energy/force design")
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    e = X[:, 0].mean(0)
    t = T[:, 0].mean(0)
    A = X[:, 1:].reshape(-1, X.shape[-1])
    B = T[:, 1:].reshape(-1, T.shape[-1])
    factor = 144 / (X.shape[1] - 1)
    H = A.T @ A + factor * ((X[:, 0] - e).T @ (X[:, 0] - e))
    rhs = A.T @ B + factor * ((X[:, 0] - e).T @ (T[:, 0] - t))
    scale = np.sqrt(H.diagonal()).clip(0.01)
    H /= scale[:, None]
    H /= scale[None, :]
    H.flat[:: len(H) + 1] += penalty
    return H, rhs / scale[:, None], scale, e, t


def solve_ridge(system):
    H, rhs, scale, e, t = system
    W = solve(H, rhs, assume_a="pos") / scale[:, None]
    return W, t - e @ W


def ridge_map(X, T, penalty):
    """Solve all affine target columns with a common energy offset convention."""
    return solve_ridge(ridge_system(X, T, penalty))


def grouped_path(X, T, folds, penalty):
    """Residual map on excluded groups and coefficient map for final refitting."""
    folds = np.asarray(folds)
    if (
        folds.shape != (len(X),)
        or folds.dtype.kind not in "iufUSb"
        or (folds.dtype.kind == "f" and not np.isfinite(folds).all())
        or (
            folds.dtype.kind in "US"
            and (np.char.str_len(np.char.strip(folds)) == 0).any()
        )
        or len(np.unique(folds)) < 2
    ):
        raise ValueError("Need multiple folds")
    residual = np.empty(T.shape, dtype=float)
    for fold in np.unique(folds):
        test = folds == fold
        W, b = ridge_map(X[~test], T[~test], penalty)
        residual[test] = X[test] @ W - T[test]
        residual[test, 0] += b
    return residual, *ridge_map(X, T, penalty)


def constrained_amplitudes(
    residual, contact, tail=1.0, bounds=(0.05, 2.0), margin=0.25
):
    """Optimize the physical coefficients after eliminating the fitted basis.

    Column zero is the intercept in each affine map. Contact rows are signed
    separating forces. Tail weighting emphasizes the largest baseline vectors.
    """
    n = residual.shape[-1] - 1
    if (
        n < 1
        or contact.ndim != 2
        or contact.shape[1] != n + 1
        or not len(contact)
        or not np.isfinite(contact).all()
        or not np.isfinite(residual).all()
        or not np.isfinite([tail, margin]).all()
        or tail < 1
        or margin <= 0
    ):
        raise ValueError("Invalid physical constraints")
    f = residual[:, 1:].reshape(-1, 3, n + 1)
    e = residual[:, 0] * np.sqrt(144 / (residual.shape[1] - 1))
    q = e.T @ e + f.reshape(-1, n + 1).T @ f.reshape(-1, n + 1)
    if tail > 1:
        norm = np.linalg.norm(f.sum(2), axis=1)
        a = f[norm >= np.quantile(norm, 0.95)].reshape(-1, n + 1)
        q += (tail - 1) * (a.T @ a)
    q /= max(np.trace(q), 1e-12)
    A = contact[:, 1:]
    lower = margin - contact[:, 0]
    scale = np.maximum(np.linalg.norm(A, axis=1), 1.0)

    def objective(x):
        u = np.r_[1.0, x]
        return u @ q @ u, 2 * (q @ u)[1:]

    result = minimize(
        objective,
        np.ones(n),
        jac=True,
        bounds=[bounds] * n,
        method="SLSQP",
        constraints=LinearConstraint(A / scale[:, None], lower / scale, np.inf),
        options={"ftol": 1e-12, "maxiter": 100},
    )
    if (
        not result.success
        or not np.isfinite(result.x).all()
        or (A @ result.x < lower - 1e-6).any()
    ):
        return None
    return result.x
