"""Optional FP64 CUDA angular inference for RichWater."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch

from rich_water import AngularPowers


@cache
def library():
    fn = ct.CDLL(str(Path(__file__).with_name("powers.so"))).powers
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7
    fn.restype = ct.c_int
    return fn


def launch(index, u, w, mom, du=None, dw=None):
    n = len(w)
    if not (
        0 < n < 2**28
        and index.shape == w.shape == (n,)
        and u.shape == (n, 3)
        and mom.ndim == 2
        and mom.shape[1] == 35
        and 0 < len(mom) < 2**25
        and index.dtype == torch.int64
        and u.is_cuda
        and u.device.index == torch.cuda.current_device()
    ):
        raise ValueError("Invalid power layout")
    if (du is None) != (dw is None) or (
        du is not None and (du.shape != u.shape or dw.shape != w.shape)
    ):
        raise ValueError("Invalid power adjoints")
    args = (index, u, w, mom, du, dw)
    for k, t in enumerate(args):
        if t is not None and (
            not t.is_contiguous()
            or t.device != u.device
            or (k and t.dtype != torch.float64)
        ):
            raise ValueError("Expected contiguous CUDA FP64 data and int64 index")
    code = library()(
        int(du is not None),
        n,
        len(mom),
        *(None if a is None else a.data_ptr() for a in args),
        torch.cuda.current_stream().cuda_stream,
    )
    if code:
        raise RuntimeError(f"CUDA moment error {code}")


class Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, index, u, w, rows):
        out = u.new_zeros((rows, 35))
        launch(index, u, w, out)
        ctx.save_for_backward(index, u, w)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        index, u, w = ctx.saved_tensors
        du, dw = torch.empty_like(u), torch.empty_like(w)
        launch(index, u, w, grad.contiguous(), du, dw)
        return None, du, dw, None


class NativePowers(AngularPowers):
    def forward(self, z, i, j, u, w):
        if self.training:
            raise ValueError("First derivatives only")
        moments = Moments.apply(2 * i + z[j], u, w, 2 * len(z))
        powers = moments.square() * self.multiplicity
        m0, m1, m2, m3, m4 = [t.sum(1) for t in powers.split((1, 3, 6, 10, 15), 1)]
        p3 = (5 * m3 - 3 * m1) / 2
        p4 = (35 * m4 - 30 * m2 + 3 * m0) / 8
        return torch.stack([p3, p4], 1).reshape(len(z), 4)


def parity():
    gen = torch.Generator(device="cuda").manual_seed(651)

    def rand(n):
        return torch.randn(n, generator=gen, device="cuda", dtype=torch.float64)

    z = torch.arange(100, device="cuda") % 2
    i = torch.arange(3072, device="cuda") % 100
    j = (i * 3 + i // 5) % 100
    u = torch.nn.functional.normalize(rand((len(i), 3)), dim=1).requires_grad_()
    w = rand(len(i))
    w[::9] = 0
    w.requires_grad_()
    field = rand((100, 4))

    def run(module):
        y = module.cuda().eval()(z, i, j, u, w)
        return y, *torch.autograd.grad(y, (u, w), field)

    ref, actual = run(AngularPowers()), run(NativePowers())
    torch.testing.assert_close(ref, actual, atol=1e-9, rtol=1e-10)
    return [float((a - b).detach().abs().max()) for a, b in zip(ref, actual)]
