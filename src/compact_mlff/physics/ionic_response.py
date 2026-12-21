"""Small-cell variational charge and dipole corrections to a fixed ionic energy."""

import math

import torch

COULOMB = 14.399645478


class Response:
    """Dense reference solver using a half-space reciprocal Gaussian kernel.

    Species-wise zero-sum charge increments leave formal ionic totals intact.
    Include the Gaussian charge self energy and subtract the dipole self field.
    Stationary solutions are detached for first energy derivatives only.
    """

    def __init__(self, x, q, groups, alpha, k, weights, self_field):
        n = len(q)
        if (
            x.dtype != torch.float64
            or x.shape != (n, 3)
            or not n
            or q.shape != (n,)
            or alpha.shape != (n,)
            or groups.shape != (n,)
            or k.ndim != 2
            or k.shape[1] != 3
            or weights.shape != (len(k),)
            or not len(k)
            or not math.isfinite(self_field)
            or any(
                not torch.isfinite(v).all() for v in (x, q, groups, alpha, k, weights)
            )
            or q.sum().abs() > 1e-9
            or (alpha <= 0).any()
            or (weights <= 0).any()
            or (alpha.reciprocal() <= self_field).any()
        ):
            raise ValueError("Invalid ionic response inputs")
        self.n = n
        self.diagonal = alpha.reciprocal().repeat_interleave(3) - self_field
        phase = x @ k.T
        self.cos, self.sin = phase.cos(), phase.sin()
        self.k, self.weights = k, weights
        self.a, self.b = q @ self.cos, q @ self.sin
        with torch.no_grad():
            same = (groups[:, None] == groups[None, :]).to(x)
            self.project = torch.eye(
                n, device=x.device, dtype=x.dtype
            ) - same / same.sum(1, keepdim=True)
            charge = self.project @ torch.cat([self.cos, self.sin], 1)
            dipole = (
                torch.cat([-self.sin, self.cos], 1)[:, None, :]
                * k.T.repeat(1, 2)[None, :, :]
            )
            design = torch.cat([charge, dipole.flatten(0, 1)], 0)
            weighted = design * weights.repeat(2)
            self.gram = weighted @ design.T
            self.rhs = -(weighted @ torch.cat([self.a, self.b]))

    def solve(self, *, hardness=None, dipoles=True):
        """Return energy in eV, charge increments in e, dipoles in eÅ and residual."""
        if hardness is None and not dipoles:
            raise ValueError("Select a response")
        if hardness is not None and (not math.isfinite(hardness) or hardness <= 0):
            raise ValueError("Expected positive charge hardness in inverse Å")
        n = self.n
        with torch.no_grad():
            active = slice(n if hardness is None else 0, None if dipoles else n)
            diagonal = torch.cat(
                [self.a.new_full((n,), hardness or 0.0), self.diagonal]
            )
            matrix = self.gram[active, active] + torch.diag(diagonal[active])
            z = torch.zeros_like(self.rhs)
            z[active] = torch.cholesky_solve(
                self.rhs[active, None], torch.linalg.cholesky(matrix)
            ).flatten()
            residual = float((matrix @ z[active] - self.rhs[active]).abs().max())
            if not math.isfinite(residual) or residual > 1e-9:
                raise ValueError("Unconverged response")
            dq = self.project @ z[:n]
            mu = z[n:].reshape(n, 3)
            cost = (
                dq.square().sum() * (hardness or 0.0)
                + self.diagonal @ mu.flatten().square()
            ) / 2
        phase = mu @ self.k.T
        da = dq @ self.cos - (phase * self.sin).sum(0)
        db = dq @ self.sin + (phase * self.cos).sum(0)
        cross = self.a * da + self.b * db
        energy = COULOMB * (
            cost + self.weights @ (cross + 0.5 * (da.square() + db.square()))
        )
        return energy, dq, mu, residual
