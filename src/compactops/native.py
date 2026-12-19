"""Stream-aware CUDA bridge. All device storage is owned by PyTorch."""

import ctypes as c
import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def library():
    path = os.environ.get("COMPACTOPS_LIBRARY")
    if not path:
        raise ValueError("Set COMPACTOPS_LIBRARY to a trusted libcompactops.so")
    lib = c.CDLL(str(Path(path).resolve(strict=True)))
    if lib.compactops_version() != 1:
        raise ValueError("Incompatible CompactOps ABI")
    for name, ints, doubles in (
        ("pairs", 1, 1),
        ("features", 6, 2),
        ("contract", 4, 0),
        ("message", 3, 0),
    ):
        fn = getattr(lib, "compactops_" + name)
        fn.argtypes = (
            [c.c_void_p]
            + [c.c_int] * ints
            + [c.c_double] * doubles
            + [c.POINTER(c.c_void_p)]
        )
        fn.restype = c.c_int
    return lib


def launch(name, params, indices, *args):
    device = args[0].device

    def dtype(i):
        if name == "pairs" and i == 3:
            return torch.uint8
        return torch.long if i < indices else torch.float64

    if device.type != "cuda" or any(
        t.device != device or not t.is_contiguous() or t.dtype != dtype(i)
        for i, t in enumerate(args)
    ):
        raise ValueError(
            "Require contiguous int64 indices and FP64 tensors on one CUDA device"
        )
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        for t in args:
            t.record_stream(stream)
        code = getattr(library(), "compactops_" + name)(
            stream.cuda_stream,
            *params,
            (c.c_void_p * len(args))(*(a.data_ptr() for a in args)),
        )
        if code:
            raise RuntimeError(f"CompactOps {name} failed with status {code}")


def features(batch, slot, net, angular):
    v = batch.v
    m, n = len(v), len(batch.z) * net.n
    k, b = len(net.centers), len(net.grid)
    coeff = net.pair[batch.z[batch.i], batch.z[batch.j]]
    if (
        v.shape != (m, 3)
        or slot.shape != (m,)
        or coeff.shape != (m, b)
        or net.centers.shape != (k,)
        or net.grid.shape != (b,)
    ):
        raise ValueError("Bad descriptor layout")
    sums = v.new_zeros((n, k, 4))
    tensors = (
        v.new_empty((n, k * (1 + angular))),
        v.new_empty((m, k * (1 + angular), 3)),
        v.new_empty(m),
        torch.empty_like(v),
        v.new_empty(m),
        torch.empty_like(v),
    )
    launch(
        "features",
        (
            m,
            n,
            k,
            b,
            int(angular),
            int(net.spec["repulsion"]),
            net.spec["cutoff"],
            net.cutoff,
        ),
        1,
        slot,
        v,
        net.centers,
        net.grid,
        coeff,
        sums,
        *tensors,
    )
    return tensors


def contraction(x, slot, jac, n, transpose):
    m, k, _ = jac.shape
    if (
        jac.shape != (m, k, 3)
        or slot.shape != (m,)
        or x.shape != ((m, 3) if transpose else (n, k))
    ):
        raise ValueError("Invalid contraction shapes")
    result = x.new_zeros((n, k) if transpose else (m, 3))
    if m:
        launch(
            "contract", (m, n, k, int(transpose)), 1, slot, jac, x.contiguous(), result
        )
    return result


def message(x, w, i, j):
    n, k = x.shape
    if i.ndim != 1 or i.shape != j.shape or w.shape != i.shape:
        raise ValueError("Invalid message shapes")
    out = x.new_zeros((n, k))
    if len(i):
        launch("message", (len(i), n, k), 2, i, j, w.contiguous(), x.contiguous(), out)
    return out
