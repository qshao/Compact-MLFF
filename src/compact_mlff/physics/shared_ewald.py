"""Fixed-cell reciprocal plan for neutral formal charges and induced response."""

import math

import torch

from .ionic_response import COULOMB, Response


class SharedEwald:
    """Reuse the response half-space for the overlapping formal Fourier modes.

    Formal Gaussian width and reciprocal wavelength are both 1 Å. The response
    uses the supplied half-space cube. No cell derivatives or stress.
    """

    def __init__(self, cell, response_k):
        if (
            cell.shape != (3, 3)
            or cell.dtype != torch.double
            or not cell.isfinite().all()
            or cell.det() <= 0
            or response_k.ndim != 2
            or response_k.shape[1] != 3
            or response_k.dtype != cell.dtype
            or response_k.device != cell.device
            or cell.requires_grad
            or response_k.requires_grad
        ):
            raise ValueError("Invalid fixed cell")
        self.cell = cell.clone()
        self.k = response_k.clone()
        indices = response_k @ cell.T / (2 * math.pi)
        if not torch.allclose(indices, indices.round(), rtol=0, atol=1e-8):
            raise ValueError("Off-grid response")
        idx = indices.round().long()
        bound = int(idx.abs().max())
        if (
            not bound
            or len(idx) != ((2 * bound + 1) ** 3 - 1) // 2
            or not self.half(idx).all()
            or len(torch.unique(idx, dim=0)) != len(idx)
        ):
            raise ValueError("Expected complete reciprocal half cube")
        limits = cell.norm(dim=1).ceil().long()
        ranges = [torch.arange(-m, m + 1, device=cell.device) for m in limits.tolist()]
        grid = torch.cartesian_prod(*ranges)
        extra = grid[self.half(grid) & (grid.abs() > bound).any(dim=1)]
        self.extra = 2 * math.pi * extra.to(cell) @ cell.inverse().T

        def weight(k):
            norm = k.square().sum(1)
            return 4 * math.pi / cell.det() * torch.exp(-0.5 * norm) / norm

        self.common = weight(response_k) * (idx.abs() <= limits).all(dim=1)
        self.outer = weight(self.extra)

    @staticmethod
    def half(grid):
        a, b, c = grid.unbind(1)
        return (a > 0) | ((a == 0) & (b > 0)) | ((a == 0) & (b == 0) & (c > 0))

    def reciprocal(self, x, q, response):
        if response.k is not self.k:
            raise ValueError("Mismatched response grid")
        common = self.common @ (response.a.square() + response.b.square())
        phase = x @ self.extra.T
        outer = self.outer @ ((q @ phase.cos()).square() + (q @ phase.sin()).square())
        return COULOMB * (common + outer - q.square().sum() / math.sqrt(2 * math.pi))


class CachedResponse(Response):
    """Reuse only position-independent projection, dipole factors and weights."""

    def __init__(self, x, plan):
        self.n = len(x)
        self.k = plan.grid.k
        self.weights = plan.weights
        self.diagonal = plan.diagonal
        self.project = plan.project
        phase = x @ self.k.T
        self.cos, self.sin = phase.cos(), phase.sin()
        self.a, self.b = plan.q @ self.cos, plan.q @ self.sin
        with torch.no_grad():
            charge = self.project @ torch.cat([self.cos, self.sin], 1)
            dipole = torch.cat([-self.sin, self.cos], 1)[:, None, :] * plan.factors
            design = torch.cat([charge, dipole.flatten(0, 1)], 0)
            weighted = design * plan.repeated
            self.gram = weighted @ design.T
            self.rhs = -(weighted @ torch.cat([self.a, self.b]))


class ResponsePlan:
    """Rebuild when the cell, species sequence or fixed physical constants change."""

    def __init__(self, cell, q, z, alpha, k, weights, self_field):
        self.grid = SharedEwald(cell, k)
        if (
            q.ndim != 1
            or not len(q)
            or z.shape != q.shape
            or alpha.shape != q.shape
            or weights.shape != (len(k),)
            or any(
                v.device != cell.device
                or v.dtype != cell.dtype
                or not v.isfinite().all()
                for v in (q, alpha, weights)
            )
            or q.sum().abs() > 1e-9
            or (alpha <= 0).any()
            or (weights <= 0).any()
            or not math.isfinite(self_field)
            or (alpha.reciprocal() <= self_field).any()
        ):
            raise ValueError("Invalid response constants")
        self.q = q.clone()
        self.weights = weights.clone()
        self.repeated = weights.repeat(2)
        self.factors = k.T.repeat(1, 2)[None, :, :]
        self.diagonal = alpha.reciprocal().repeat_interleave(3) - self_field
        same = (z[:, None] == z[None, :]).to(cell)
        self.project = torch.eye(
            len(q), dtype=q.dtype, device=q.device
        ) - same / same.sum(1, keepdim=True)

    def evaluate(self, x):
        if (
            x.shape != (len(self.q), 3)
            or x.dtype != self.q.dtype
            or x.device != self.q.device
        ):
            raise ValueError("Invalid coordinates")
        response = CachedResponse(x, self)
        return response, self.grid.reciprocal(x, self.q, response)
