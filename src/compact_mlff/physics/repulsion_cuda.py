"""Optional Triton kernel for first derivatives with fixed FP64 inference weights."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _evaluate(R, M, C, W, E, DR, DM, DC, n, ENV: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    r = tl.load(R + idx, mask, 0.0)
    m = tl.load(M + idx, mask, 0.0)
    c = tl.load(C + idx, mask, 0.0)
    e = tl.full([BLOCK], 0.0, tl.float64)
    dr = tl.full([BLOCK], 0.0, tl.float64)
    dm = tl.full([BLOCK], 0.0, tl.float64)
    dc = tl.full([BLOCK], 0.0, tl.float64)
    for j in tl.static_range(3):
        # Integer hundredths ensure conversion at FP64 precision.
        knot = 215 if j == 0 else (235 if j == 1 else 260)
        a = tl.maximum((knot - r * 100.0) / 100.0, 0.0)
        if ENV:
            w00 = tl.load(W + j * 4)
            w01 = tl.load(W + j * 4 + 1)
            w10 = tl.load(W + j * 4 + 2)
            w11 = tl.load(W + j * 4 + 3)
            left = w00 * (1.0 - c) + w01 * c
            right = w10 * (1.0 - c) + w11 * c
            coef = left * (1.0 - m) + right * m
            dm += a * a * a * (right - left)
            dc += a * a * a * ((1.0 - m) * (w01 - w00) + m * (w11 - w10))
        else:
            coef = tl.load(W + j)
        e += a * a * a * coef
        dr -= 3.0 * a * a * coef
    tl.store(E + idx, e, mask)
    tl.store(DR + idx, dr, mask)
    tl.store(DM + idx, dm, mask)
    tl.store(DC + idx, dc, mask)


class _Energy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, m, c, w):
        e, dr, dm, dc = [torch.empty_like(r) for _ in range(4)]
        if r.numel():
            with torch.cuda.device(r.device):
                _evaluate[(triton.cdiv(len(r), 128),)](
                    r, m, c, w, e, dr, dm, dc, len(r), w.numel() == 12, 128
                )
        ctx.save_for_backward(dr, dm, dc)
        return e.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        dr, dm, dc = ctx.saved_tensors
        return grad * dr, grad * dm, grad * dc, None


def fused_energy(r, m, c, weights, width):
    if (
        not r.is_cuda
        or r.ndim != 1
        or m.shape != r.shape
        or c.shape != r.shape
        or weights.requires_grad
        or width not in (3, 12)
        or weights.shape != (width,)
        or any(
            v.device != r.device or v.dtype != torch.float64 for v in (r, m, c, weights)
        )
    ):
        raise ValueError("Expected aligned CUDA FP64 vectors and fixed weights")
    return _Energy.apply(
        r.contiguous(), m.contiguous(), c.contiguous(), weights.contiguous()
    )
