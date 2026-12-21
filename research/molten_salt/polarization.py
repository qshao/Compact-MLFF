"""Small-cell reference for damped periodic induction, in eV, Å and e.

The reciprocal Gaussian kernel is an explicit physical approximation here.
It adds induction only to the existing ionic energy, without duplicating q-q.
Use the same fixed cell and k-vector set for each displaced pair.
"""

from math import pi, sqrt

import torch
from torch import nn

COULOMB = 14.399645478


class Induction(nn.Module):
    def __init__(self, cell, sigma=1.1, limit=8):
        super().__init__()
        if cell.dtype != torch.float64 or not cell.det() > 0 or sigma <= 0 or limit < 1:
            raise ValueError("Invalid induction parameters")
        ids = torch.arange(-limit, limit + 1, dtype=cell.dtype, device=cell.device)
        grid = torch.cartesian_prod(ids, ids, ids)
        # Retain one of k,-k. k=0 corresponds to the omitted uniform mode.
        a, b, c = grid.unbind(1)
        grid = grid[(a > 0) | ((a == 0) & (b > 0)) | ((a == 0) & (b == 0) & (c > 0))]
        k = 2 * pi * grid @ cell.inverse().T
        k2 = k.square().sum(1)
        self.register_buffer("k", k)
        self.register_buffer(
            "weights", 8 * pi * torch.exp(-0.5 * sigma**2 * k2) / (cell.det() * k2)
        )
        # Isotropic k-space dipole self field of erf(r/(sqrt(2)sigma))/r.
        self.self_field = sqrt(2 / pi) / (3 * sigma**3)

    def terms(self, x, q, alpha):
        if (
            x.shape != (len(q), 3)
            or q.ndim != 1
            or alpha.shape != q.shape
            or q.sum().abs() > 1e-8
        ):
            raise ValueError("Expected neutral point charges")
        if (
            not torch.isfinite(alpha).all()
            or (alpha <= 0).any()
            or alpha.max() * self.self_field >= 1
        ):
            raise ValueError("Positive definiteness is not assured")
        phase = x @ self.k.T
        cos, sin = phase.cos(), phase.sin()
        a, b = cos.T @ q, sin.T @ q
        # The two terms are real and imaginary parts of i k·mu exp(i k·x).
        field = (sin * (a * self.weights) - cos * (b * self.weights)) @ self.k
        coeff = alpha.reciprocal() - self.self_field

        def hessian(mu):
            p = mu @ self.k.T
            u = (p * sin).sum(0)
            v = (p * cos).sum(0)
            return (
                coeff[:, None] * mu
                + (sin * (u * self.weights) + cos * (v * self.weights)) @ self.k
            )

        return field, hessian

    def forward(self, x, q, alpha, iterations=1, tol=1e-9):
        field, h = self.terms(x, q, alpha)
        if iterations < 1:
            raise ValueError("Need positive iteration count")
        # The one-step estimate is field-conditioned. Additional steps solve
        # the symmetric positive-definite dipole system by preconditioned CG.
        mu = alpha[:, None] * field
        residual = field - h(mu)
        p = alpha[:, None] * residual
        rr = (p * residual).sum()
        n = 1
        for step in range(1, iterations):
            if residual.detach().abs().max() <= tol:
                break
            hp = h(p)
            scale = rr / (p * hp).sum()
            mu = mu + scale * p
            residual = residual - scale * hp
            y = alpha[:, None] * residual
            next_rr = (y * residual).sum()
            p = y + (next_rr / rr) * p
            rr = next_rr
            n = step + 1
        # Differentiate this variational energy through every executed update.
        energy = COULOMB * ((0.5 * h(mu) - field) * mu).sum()
        return energy, mu, (field - h(mu)).detach().abs().max(), n
