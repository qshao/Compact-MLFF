"""Differentiable force contraction and cached conservative model evaluation."""

from dataclasses import dataclass

import torch

from . import native
from .geometry import Batch, reduce_sum, reference


@torch.library.custom_op("compactops::contract", mutates_args=())
def contract(
    x: torch.Tensor, slot: torch.Tensor, jac: torch.Tensor, n: int, transpose: bool
) -> torch.Tensor:
    """Jacobian pullback or its adjoint. The geometric Jacobian is frozen."""
    if jac.requires_grad:
        raise ValueError("Use a fixed descriptor Jacobian")
    if x.is_cuda:
        return native.contraction(x, slot, jac, n, transpose)
    if transpose:
        return reduce_sum((jac * x[:, None, :]).sum(2), slot, n)
    return (x[slot, :, None] * jac).sum(1)


@contract.register_fake
def _(x, slot, jac, n, transpose):
    return x.new_empty((n, jac.shape[1]) if transpose else (slot.shape[0], 3))


def save_contract(ctx, inputs, output):
    _, slot, jac, ctx.n, ctx.transpose = inputs
    ctx.save_for_backward(slot, jac)


def reverse(ctx, g):
    slot, jac = ctx.saved_tensors
    return contract(g, slot, jac, ctx.n, not ctx.transpose), None, None, None, None


contract.register_autograd(reverse, setup_context=save_contract)


@torch.library.custom_op("compactops::message", mutates_args=())
def message(
    x: torch.Tensor, w: torch.Tensor, i: torch.Tensor, j: torch.Tensor
) -> torch.Tensor:
    if x.is_cuda:
        return native.message(x, w, i, j)
    return reduce_sum(x[j] * w[:, None], i, len(x))


@message.register_fake
def _(x, w, i, j):
    return torch.empty_like(x)


def save_message(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def reverse_message(ctx, g):
    x, w, i, j = ctx.saved_tensors
    return message(g, w, j, i), (g[i] * x[j]).sum(1), None, None


message.register_autograd(reverse_message, setup_context=save_message)


@dataclass(frozen=True)
class Cache:
    batch: Batch
    slot: torch.Tensor
    x: torch.Tensor
    jac: torch.Tensor
    weight: torch.Tensor
    dw: torch.Tensor
    energy: torch.Tensor
    de: torch.Tensor
    backend: str
    binding: tuple

    def size(self):
        return sum(
            t.numel() * t.element_size()
            for obj in (self, self.batch)
            for t in vars(obj).values()
            if isinstance(t, torch.Tensor)
        )


def binding(net, batch):
    return (
        tuple(t._version for t in vars(batch).values() if isinstance(t, torch.Tensor)),
        net.spec["family"],
        net.spec["cutoff"],
        net.spec["repulsion"],
        net.cutoff,
        tuple((id(v), v._version) for v in (net.pair, net.centers, net.grid, net.one)),
        net.prior["weights"][0],
    )


@torch.no_grad()
def prepare(net, batch, backend="torch"):
    """Bind to the frozen buffers of one residual model. Rebuild after geometry changes."""
    i, j, z, v = batch.i, batch.j, batch.z, batch.v
    if backend not in ("torch", "cuda") or (backend == "cuda" and not v.is_cuda):
        raise ValueError("Select torch or an available CUDA device")
    if (
        net.grid.device != v.device
        or net.grid.dtype != torch.float64
        or ((z < 0) | (z >= net.n)).any()
    ):
        raise ValueError("Check FP64 device and element indices")
    slot = i * net.n + z[j]
    angular = net.spec["family"] != "radial"
    if backend == "cuda" and len(v):
        tensors = native.features(batch, slot, net, angular)
    else:
        tensors = reference(
            v,
            (i, j, z),
            net.centers,
            net.spec["cutoff"],
            net.pair,
            net.grid,
            net.cutoff,
            net.spec["repulsion"],
            angular,
        )
    x, jac, w, dw, e, de = tensors
    energy = (
        batch.energy
        + reduce_sum(e, batch.edge, len(batch.sizes))
        + e.new_tensor(batch.sizes) * net.prior["weights"][0]
    )
    return Cache(batch, slot, x, jac, w, dw, energy, de, backend, binding(net, batch))


@torch.enable_grad()
def evaluate(net, cache, training=False):
    """Return per-frame total energies, packed forces and optional 3x3 stresses."""
    if binding(net, cache.batch) != cache.binding:
        raise ValueError("Stale descriptor cache")
    b = cache.batch
    i, j, z = b.i, b.j, b.z
    x = cache.x.detach().requires_grad_(True)
    parts = [
        net.one[z],
        *(p.reshape(len(z), -1) for p in x.split(len(net.centers), dim=1)),
    ]
    h = net.body(torch.cat(parts, dim=1))
    args = [x]
    custom = cache.backend == "cuda" or not h.is_cuda
    if net.spec["family"] == "message":
        w = cache.weight.detach().requires_grad_(True)
        args.append(w)
        m = message(h, w, i, j) if custom else reduce_sum(h[j] * w[:, None], i, len(z))
        h = h + net.update(torch.cat((h, m / 10), dim=1))
    atom = 0.1 * net.output(h).flatten()
    energies = cache.energy + reduce_sum(atom, b.node, len(b.sizes))
    dx, *rest = torch.autograd.grad(
        atom.sum(), args, create_graph=training, retain_graph=training
    )
    grad = (
        contract(dx, cache.slot, cache.jac, len(x), False)
        if custom
        else (dx[cache.slot, :, None] * cache.jac).sum(1)
    )
    grad = grad + cache.de
    if rest:
        grad = grad + rest[0][:, None] * cache.dw
    forces = reduce_sum(grad, i, len(z)).index_add(0, j, -grad) + b.forces
    stress = None
    if b.volumes is not None:
        stress = (
            reduce_sum(b.v[:, :, None] * grad[:, None, :], b.edge, len(b.sizes))
            / b.volumes[:, None, None]
        )
    if not training:
        return (
            energies.detach(),
            forces.detach(),
            None if stress is None else stress.detach(),
        )
    return energies, forces, stress
