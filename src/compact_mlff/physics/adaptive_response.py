"""Conservative, spatially adaptive charge and dipole refinement for small cells."""

import math
from dataclasses import dataclass

import torch

from .ionic_response import COULOMB


@dataclass(frozen=True)
class Policy:
    onset: float
    saturation: float
    hardness: float = 8.0

    def __post_init__(self):
        if not (
            0 <= self.onset < self.saturation
            and self.hardness > 0
            and all(
                math.isfinite(t) for t in (self.onset, self.saturation, self.hardness)
            )
        ):
            raise ValueError("Invalid response policy")

    def weights(self, score):
        t = ((score - self.onset) / (self.saturation - self.onset)).clamp(0, 1)
        return t.pow(3) * (10 - 15 * t + 6 * t.square())


def charge_map(groups, g):
    """Symmetric zero-sum transfer within each active species; zero for a singleton."""
    same = (groups[:, None] == groups[None, :]).to(g)
    total = same @ g
    return torch.diag(g) - same * g[:, None] * (g / total)[None, :]


class AdaptiveResponse:
    """Use a shared field and one damped dipole step, then refine only active ions.

    The response solve is stationary. Use first spatial energy derivatives only.
    Reciprocal vectors and weights use the Induction half-space convention.
    """

    def __init__(self, x, q, groups, alpha, k, weights, self_field):
        n = len(q)
        if (
            not n
            or x.shape != (n, 3)
            or q.shape != (n,)
            or alpha.shape != (n,)
            or groups.shape != (n,)
            or k.ndim != 2
            or k.shape[1] != 3
            or not len(k)
            or weights.shape != (len(k),)
            or any(
                t.dtype != torch.float64 or t.device != x.device
                for t in (x, q, alpha, k, weights)
            )
            or groups.device != x.device
            or not math.isfinite(self_field)
            or any(not t.isfinite().all() for t in (x, q, groups, alpha, k, weights))
            or q.sum().abs() > 1e-9
            or (alpha <= 0).any()
            or (weights <= 0).any()
            or (alpha.reciprocal() <= self_field).any()
        ):
            raise ValueError("Invalid response inputs")
        self.groups = groups
        self.alpha = alpha
        self.k = k
        self.weights = weights
        self.diag = alpha.reciprocal() - self_field
        phase = x @ k.T
        self.c = phase.cos()
        self.s = phase.sin()
        self.a = q @ self.c
        self.b = q @ self.s

        def field(a, b):
            return (self.s * (weights * a) - self.c * (weights * b)) @ k

        initial = alpha[:, None] * field(self.a, self.b)
        a, b = self.components(initial)
        phi = self.c @ (weights * a) + self.s @ (weights * b)
        for species in groups.unique():
            mask = groups == species
            phi = phi - mask * phi[mask].mean()
        residual = field(a, b) - self.diag[:, None] * initial
        self.qscore = phi.square()
        self.pscore = alpha * residual.square().sum(1)
        self.mu = initial + 0.7 * alpha[:, None] * residual
        self.re, self.im = self.components(self.mu)
        self.base = self.energy(self.re, self.im, self.mu)

    def components(self, mu):
        proj = mu @ self.k.T
        return self.a - (proj * self.s).sum(0), self.b + (proj * self.c).sum(0)

    def energy(self, re, im, mu):
        return (
            0.5
            * COULOMB
            * (
                self.weights
                @ (re.square() + im.square() - self.a.square() - self.b.square())
                + self.diag @ mu.square().sum(1)
            )
        )

    def solve(self, policy, *, uniform=None):
        """Energy, induced charge, dipoles, gate and solve residual. Uniform endpoints are controls."""
        score = 0.5 * COULOMB * (self.qscore / policy.hardness + self.pscore)
        if uniform is not None and uniform not in (0, 1):
            raise ValueError("Expected zero or one")
        gate = (
            policy.weights(score)
            if uniform is None
            else torch.full_like(score, uniform)
        )
        ids = torch.where(gate > 0)[0]
        n = len(ids)
        if not n:
            return self.base, torch.zeros_like(score), self.mu, gate, 0.0
        g = gate[ids]
        transfer = charge_map(self.groups[ids], g)
        c, s = self.c[ids], self.s[ids]
        d = self.diag[ids]
        with torch.no_grad():
            charge = transfer @ torch.cat([c, s], 1)
            dipole = (
                torch.cat([-s, c], 1)[:, None, :] * self.k.T.repeat(1, 2)[None, :, :]
            ) * g[:, None, None]
            design = torch.cat([charge, dipole.flatten(0, 1)], 0)
            wd = design * self.weights.repeat(2)
            h = wd @ design.T
            h.diagonal().add_(
                torch.cat([g.new_full((n,), policy.hardness), d.repeat_interleave(3)])
            )
            rhs = -(wd @ torch.cat([self.re, self.im]))
            rhs[n:] -= ((d * g)[:, None] * self.mu[ids]).flatten()
            z = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(h)).flatten()
            residual = float((h @ z - rhs).abs().max())
            if not math.isfinite(residual) or residual > 1e-9:
                raise ValueError("Unconverged refinement")
        dq = transfer @ z[:n]
        p = z[n:].view(n, 3)
        delta = g[:, None] * p
        proj = delta @ self.k.T
        re = self.re + dq @ c - (proj * s).sum(0)
        im = self.im + dq @ s + (proj * c).sum(0)
        mu = self.mu.index_add(0, ids, delta)
        # Keep the inactive variables regularized as their physical contribution vanishes.
        cost = policy.hardness * z[:n].square().sum() + d @ (
            (1 - g.square()) * p.square().sum(1)
        )
        energy = self.energy(re, im, mu) + 0.5 * COULOMB * cost
        return energy, torch.zeros_like(gate).index_add(0, ids, dq), mu, gate, residual
