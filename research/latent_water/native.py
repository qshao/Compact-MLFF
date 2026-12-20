"""Native assignment and its adjoint for the pinned torch-pme interpolator."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch


@cache
def library():
    fn = ct.CDLL(str(Path(__file__).with_name("stencil.so"))).assign_mesh
    fn.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 7
    fn.restype = ct.c_int
    return fn


def launch(backward, u, w, q, mesh, du=None, dq=None):
    n, c = q.shape
    if (
        u.shape != (n, 3)
        or w.shape != (6, n, 3)
        or mesh.ndim != 4
        or any(d <= 0 or d & (d - 1) for d in mesh.shape[1:])
        or mesh.shape[0] != c
        or (
            backward
            and (du is None or dq is None or du.shape != u.shape or dq.shape != q.shape)
        )
        or not 0 < n < 2**25
        or not 0 < c <= 9
    ):
        raise ValueError("Invalid CUDA stencil layout")
    if not u.is_cuda or u.device.index != torch.cuda.current_device():
        raise ValueError("Active CUDA device required")
    args = (u, w, q, mesh, du, dq)
    if any(
        t.dtype != torch.float64 or t.device != u.device or not t.is_contiguous()
        for t in args
        if t is not None
    ):
        raise ValueError("Contiguous FP64 inputs on one GPU required")
    code = library()(
        int(backward),
        n,
        c,
        *mesh.shape[1:],
        *(t.data_ptr() if t is not None else None for t in args),
        torch.cuda.current_stream().cuda_stream,
    )
    if code:
        raise RuntimeError(f"CUDA stencil error {code}")


class Assignment(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, q, interpolator, shape):
        w = interpolator._compute_1d_weights(u - (u.floor() + 0.5)).contiguous()
        mesh = q.new_zeros((q.shape[1], *shape))
        launch(False, u, w, q, mesh)
        ctx.save_for_backward(u, w, q)
        return mesh

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        u, w, q = ctx.saved_tensors
        du = torch.zeros_like(u)
        dq = torch.zeros_like(q)
        launch(True, u, w, q, grad.contiguous(), du, dq)
        return du, dq, None, None
