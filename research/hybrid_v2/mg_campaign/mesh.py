"""Variational particle mesh for fixed orthorhombic MgCl2 supercells.

A single scalar mesh encodes charge and dipole density. The transpose of the
same operator interpolates the potential and field during the linear solve.
The stationary energy retains the derivative of the local dipole cost.
"""

import math

import torch
from torch.nn.functional import pad

from compact_mlff.physics.ionic_response import COULOMB


def spline(t, order):
    """Centered cardinal B splines and their grid-coordinate derivatives."""
    if order < 4 or order % 2:
        raise ValueError("Even interpolation order required")
    b = torch.ones_like(t[..., None])
    for m in range(2, order + 1):
        u = t[..., None] + torch.arange(m - 1, device=t.device, dtype=t.dtype).flip(0)
        left = pad(b * u, (1, 0))
        right = pad(b * (m - 1 - u), (0, 1))
        if m == order:
            derivative = pad(b, (1, 0)) - pad(b, (0, 1))
        b = (left + right) / (m - 1)
    return b, derivative


def product(x, y, z):
    return (
        (x[:, :, None] * y[:, None, :])[:, :, :, None] * z[:, None, None, :]
    ).flatten(1)


class Mesh:
    """Fixed resolution relative to the 32-unit training cell, FP64 only."""

    def __init__(self, cell, z, q, alpha, repeats, resolution=40, order=8):
        if (
            cell.shape != (3, 3)
            or cell.dtype != torch.double
            or cell.requires_grad
            or not torch.isfinite(cell).all()
            or not torch.equal(cell, torch.diag(cell.diag()))
            or (cell.diag() <= 0).any()
            or len(repeats) != 3
            or any(type(v) is not int or v < 1 for v in repeats)
            or q.shape != z.shape
            or z.shape != alpha.shape
            or z.ndim != 1
            or not z.numel()
            or z.dtype != torch.long
            or q.dtype != cell.dtype
            or alpha.dtype != cell.dtype
            or any(v.device != cell.device for v in (z, q, alpha))
            or abs(q.sum()) > 1e-9
            or not torch.isfinite(q).all()
            or not torch.isfinite(alpha).all()
            or (alpha <= 0).any()
            or (z < 0).any()
            or (z > 1).any()
            or order % 2
            or order < 4
            or resolution % 2
        ):
            raise ValueError("Invalid mesh or species")
        self.order = order
        self.shape = tuple(r * resolution for r in repeats)
        self.size = math.prod(self.shape)
        self.step = cell.new_tensor(self.shape) / cell.diag()
        limits = cell.diag().ceil()
        response = cell.new_tensor(repeats) * 10
        if (cell.new_tensor(self.shape) <= 2 * torch.maximum(limits, response)).any():
            raise ValueError("Nyquist mode inside reciprocal support")
        self.formal = pad(q[:, None], (0, 3))
        self.selfterm = q.square().sum() / math.sqrt(2 * math.pi)
        self.penalty = alpha.reciprocal() - math.sqrt(2 / math.pi) / (3 * 1.1**3)
        if (self.penalty <= 0).any():
            raise ValueError("Negative dipole cost")
        self.indicator = torch.stack((z == 0, z == 1), dim=1).to(cell)
        self.mean = self.indicator / self.indicator.sum(0).clamp_min(1)
        self.offset = torch.arange(order, device=cell.device) - order // 2 + 1
        args = {"device": cell.device, "dtype": cell.dtype}
        freq = [
            (torch.fft.rfftfreq if j == 2 else torch.fft.fftfreq)(m, **args)
            for j, m in enumerate(self.shape)
        ]
        axes = torch.meshgrid(*freq, indexing="ij")
        k2 = 0
        window = 1
        formal = induced = True
        for i, t in enumerate(axes):
            n = (t * self.shape[i]).round()
            k2 = k2 + (n * (2 * math.pi) / cell[i, i]).square()
            window = window * torch.sinc(t).pow(2 * order)
            formal = formal & (n.abs() <= limits[i])
            induced = induced & (n.abs() <= response[i])
        factor = (
            4
            * math.pi
            * self.size
            / cell.det()
            / window
            / k2.clamp_min(1e-16)
            * (k2 > 0)
        )
        self.kernel = factor * induced * torch.exp(-0.5 * 1.1**2 * k2)
        self.delta = factor * formal * torch.exp(-0.5 * k2) - self.kernel

    def stencil(self, x):
        scaled = x * self.step
        lower = scaled.floor()
        b, d = spline(scaled - lower, self.order)
        indices = lower.long()[:, :, None] + self.offset
        i, j, k = [v % m for v, m in zip(indices.unbind(1), self.shape, strict=True)]
        index = (
            ((i[:, :, None] * self.shape[1] + j[:, None, :]) * self.shape[2])[
                :, :, :, None
            ]
            + k[:, None, None, :]
        ).flatten(1)
        a, b, c = b.unbind(1)
        da, db, dc = (d * self.step[None, :, None]).unbind(1)
        return index.flatten(), torch.stack(
            (product(a, b, c), product(da, b, c), product(a, db, c), product(a, b, dc)),
            1,
        )

    def project(self, y):
        means = self.mean.T @ y[:, 0]
        return torch.cat([(y[:, 0] - self.indicator @ means)[:, None], y[:, 1:]], 1)

    def apply(self, stencil, y, kernel):
        index, w = stencil
        values = torch.bmm(y[:, None, :], w).flatten()
        rho = values.new_zeros(self.size).index_add_(0, index, values).view(self.shape)
        potential = torch.fft.irfftn(torch.fft.rfftn(rho) * kernel, s=self.shape)
        field = potential.reshape(-1).index_select(0, index).view(len(y), -1, 1)
        return torch.bmm(w, field).squeeze(-1)

    def energy(self, x, damp, iterations, initial=None):
        """Return scalar energy, converged increments and true projected residual."""
        index, weights = self.stencil(x)
        stencil = (index, weights.detach())
        cost = torch.cat(
            [
                torch.full_like(damp[:, None], 8.0),
                (self.penalty + damp)[:, None].expand(-1, 3),
            ],
            1,
        )
        with torch.no_grad():

            def field(y):
                return self.project(self.apply(stencil, y, self.kernel))

            y = (
                torch.zeros_like(self.formal)
                if initial is None
                else self.project(initial)
            )
            r = -field(self.formal + y) - cost * y
            inv = cost.reciprocal()
            direction = inv * r
            rz = (r * direction).sum()
            for _ in range(iterations):
                image = field(direction) + cost * direction
                step = rz / (direction * image).sum().clamp_min(1e-60)
                y = y + step * direction
                r = r - step * image
                z = inv * r
                next_rz = (r * z).sum()
                direction = z + (next_rz / rz.clamp_min(1e-60)) * direction
                rz = next_rz
            y = self.project(y)
            total = self.formal + y
            potential = self.apply(stencil, total, self.kernel)
            residual = (self.project(potential) + cost * y).abs().amax()
        # Differentiate only spread and gather. The FFT operator is symmetric.
        # Using the full bilinear form in eager mode also tests that symmetry.
        full = (index, weights)
        reciprocal = (total * self.apply(full, total, self.kernel)).sum() + (
            self.formal * self.apply(full, self.formal, self.delta)
        ).sum()
        energy = 0.5 * (reciprocal + (cost * y.square()).sum()) - self.selfterm
        return COULOMB * energy, y, residual
