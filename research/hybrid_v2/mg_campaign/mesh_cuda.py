"""FP64 fused spread and interpolation for the MgCl2 variational mesh.

The symmetric operator acts on (dq, mu_x, mu_y, mu_z). At stationarity
the force uses the gradient and Hessian of the same interpolation spline.
Only first position derivatives are supported.
"""

import torch
import triton
import triton.language as tl
from torch.nn.functional import pad

from .mesh import COULOMB, Mesh, spline


@triton.jit
def _stencil(
    Indices,
    Basis,
    Source,
    Grid,
    Result,
    Grad,
    NY: tl.constexpr,
    NZ: tl.constexpr,
    P: tl.constexpr,
    B: tl.constexpr,
    SPREAD: tl.constexpr,
    FINAL: tl.constexpr,
):
    n = tl.program_id(0)
    t = tl.arange(0, B)
    valid = t < P * P * P
    a = t // (P * P)
    b = t // P % P
    c = t % P
    ptr = Indices + n * (3 * P)
    idx = (
        tl.load(ptr + a, valid, 0) * NY + tl.load(ptr + P + b, valid, 0)
    ) * NZ + tl.load(ptr + 2 * P + c, valid, 0)
    basis = Basis + n * (9 * P)
    x = tl.load(basis + a, valid, 0.0)
    y = tl.load(basis + P + b, valid, 0.0)
    z = tl.load(basis + 2 * P + c, valid, 0.0)
    dx = tl.load(basis + 3 * P + a, valid, 0.0)
    dy = tl.load(basis + 4 * P + b, valid, 0.0)
    dz = tl.load(basis + 5 * P + c, valid, 0.0)
    if SPREAD or FINAL:
        q = tl.load(Source + 4 * n)
        mx = tl.load(Source + 4 * n + 1)
        my = tl.load(Source + 4 * n + 2)
        mz = tl.load(Source + 4 * n + 3)
    if SPREAD:
        val = (q * x + mx * dx) * y * z + x * (my * dy * z + mz * y * dz)
        tl.atomic_add(Grid + idx, val, valid, sem="relaxed")
    else:
        val = tl.load(Grid + idx, valid, 0.0)
        gx = tl.sum(val * dx * y * z, 0)
        gy = tl.sum(val * x * dy * z, 0)
        gz = tl.sum(val * x * y * dz, 0)
        tl.store(Result + 4 * n, tl.sum(val * x * y * z, 0))
        tl.store(Result + 4 * n + 1, gx)
        tl.store(Result + 4 * n + 2, gy)
        tl.store(Result + 4 * n + 3, gz)
        if FINAL:
            xx = tl.load(basis + 6 * P + a, valid, 0.0)
            yy = tl.load(basis + 7 * P + b, valid, 0.0)
            zz = tl.load(basis + 8 * P + c, valid, 0.0)
            xy = tl.sum(val * dx * dy * z, 0)
            xz = tl.sum(val * dx * y * dz, 0)
            yz = tl.sum(val * x * dy * dz, 0)
            tl.store(
                Grad + 3 * n,
                q * gx + mx * tl.sum(val * xx * y * z, 0) + my * xy + mz * xz,
            )
            tl.store(
                Grad + 3 * n + 1,
                q * gy + mx * xy + my * tl.sum(val * x * yy * z, 0) + mz * yz,
            )
            tl.store(
                Grad + 3 * n + 2,
                q * gz + mx * xz + my * yz + mz * tl.sum(val * x * y * zz, 0),
            )


def compressed(mesh, x):
    scaled = x * mesh.step
    lower = scaled.floor()
    t = scaled - lower
    b, d = spline(t, mesh.order)
    # Derivative of the order p-1 spline, padded as for a first difference.
    if mesh.order == 4:
        low = torch.stack([t - 1, 1 - 2 * t, t], dim=-1)
    else:
        below, _ = spline(t, mesh.order - 2)
        low = pad(below, (1, 0)) - pad(below, (0, 1))
    dd = pad(low, (1, 0)) - pad(low, (0, 1))
    step = mesh.step[None, :, None]
    weights = torch.stack([b, d * step, dd * step.square()], dim=1)
    index = lower.int()[:, :, None] + mesh.offset.int()
    indices = torch.stack(
        [v % m for v, m in zip(index.unbind(1), mesh.shape, strict=True)], 1
    )
    return indices, weights


class FusedMesh(Mesh):
    def fused(self, stencil, y, kernel, final=False):
        idx, basis = stencil
        n = len(y)
        p = self.order
        if (
            p**3 > 2048
            or self.size >= 2**31
            or not y.is_cuda
            or y.dtype != torch.double
            or y.shape != (len(self.formal), 4)
        ):
            raise ValueError("Unsupported stencil or response")
        args = (self.shape[1], self.shape[2], p, triton.next_power_of_2(p**3))
        y = y.contiguous()
        rho = y.new_zeros(self.shape)
        out = torch.empty_like(y)
        gradient = y.new_empty((n, 3)) if final else None
        _stencil[(n,)](idx, basis, y, rho, None, None, *args, True, False)
        phi = torch.fft.irfftn(torch.fft.rfftn(rho) * kernel, s=self.shape).contiguous()
        _stencil[(n,)](idx, basis, y, phi, out, gradient, *args, False, final)
        return out, gradient

    def energy(self, x, damp, iterations, initial=None):
        cost = torch.cat(
            [
                torch.full_like(damp[:, None], 8.0),
                (self.penalty + damp)[:, None].expand(-1, 3),
            ],
            1,
        )
        with torch.no_grad():
            stencil = compressed(self, x)

            def field(u):
                return self.project(self.fused(stencil, u, self.kernel)[0])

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
            potential, g = self.fused(stencil, total, self.kernel, True)
            residual = (self.project(potential) + cost * y).abs().amax()
            correction, h = self.fused(stencil, self.formal, self.delta, True)
            reciprocal = (total * potential).sum() + (self.formal * correction).sum()
        energy = 0.5 * (reciprocal + (cost * y.square()).sum()) - self.selfterm
        return COULOMB * (energy + ((x - x.detach()) * (g + h)).sum()), y, residual
