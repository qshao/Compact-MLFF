"""Ridge refit with lower bounds on signed separating forces."""

import numpy as np
from scipy.linalg import cholesky, lstsq, solve_triangular
from scipy.optimize import LinearConstraint, minimize, nnls

from .projection import ridge_system, solve_ridge


def contact_fit(X, y, penalty, rows, fixed, margin=0.25):
    """Minimize the same normalized ridge objective under rows @ w + fixed >= margin."""
    if (
        X.ndim != 3
        or y.shape != X.shape[:2]
        or rows.ndim != 2
        or not len(rows)
        or rows.shape[1] != X.shape[-1]
        or fixed.shape != (len(rows),)
        or not np.isfinite(margin)
        or margin <= 0
        or not np.isfinite(rows).all()
        or not np.isfinite(fixed).all()
    ):
        raise ValueError("Invalid contact problem")
    system = ridge_system(X, y[:, :, None], penalty)
    W, b = solve_ridge(system)
    w = W[:, 0]
    deficit = margin - fixed - rows @ w
    if deficit.max() <= 0:
        return w, float(b[0])
    H, _, units, _, _ = system
    # Whiten before solving the dual. Avoid squaring conditioning in the
    # contact Gram matrix. Use a thin QR since there are few active contacts.
    L = cholesky(H, lower=True)
    D = solve_triangular(L, rows.T / units[:, None], lower=True)
    scale = np.maximum(np.linalg.norm(D, axis=0), 1e-15)
    Q, R = np.linalg.qr(D / scale, mode="reduced")
    rhs = deficit / scale
    z = lstsq(R.T, rhs, lapack_driver="gelsy")[0]
    if np.max(np.abs(R.T @ z - rhs)) <= 1e-8:
        dual, _ = nnls(R, z, maxiter=20 * len(rows))
        step = R @ dual
    else:
        # Dependent rows can have compatible inequalities even when their
        # equalities cannot all be active. Solve in the small QR subspace.
        result = minimize(
            lambda u: (0.5 * (u @ u), u),
            np.zeros(R.shape[0]),
            jac=True,
            method="SLSQP",
            constraints=LinearConstraint(R.T, rhs, np.inf),
            options={"ftol": 1e-12},
        )
        if not result.success:
            raise ValueError("No verified feasible refit")
        step = result.x
    v = w + solve_triangular(L.T, Q @ step) / units
    if not np.isfinite(v).all() or np.min(rows @ v + fixed) < margin - 1e-5:
        raise ValueError("No verified feasible refit")
    return v, float((y[:, 0] - X[:, 0] @ v).mean())
