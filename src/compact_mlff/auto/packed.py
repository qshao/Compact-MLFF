"""Opt-in frozen-geometry batches with per-frame force and stress losses."""

import statistics
import time

import torch

from compactops import Batch, evaluate, prepare
from compactops.geometry import reduce_sum


def _time(fn):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _compute(net, cache, params, targets, sizes, scales, weights, p):
    """Use frame-wise means and stop-gradient weighting exactly as in serial mode."""
    energy, force, stress = evaluate(net, cache, True)
    y, f, s, mask = targets

    def mean(value):
        return reduce_sum(value, cache.batch.node, len(sizes)) / sizes

    terms = [
        ((energy - y) / sizes / scales[0]).square(),
        mean(((force - f) / scales[1]).square().mean(1)),
    ]
    if s is not None:
        terms.append(((stress - s) / scales[2]).square().mean((1, 2)) * mask)
    if p["physical_penalty"]:
        excess = (force.norm(dim=1) - f.norm(dim=1) - scales[1]).relu()
        terms.append(p["physical_penalty"] * mean((excess / scales[1]).square()))
    parts = torch.stack(terms, 1)
    balanced = parts.detach().clamp_min(0.01).rsqrt().clamp(0.25, 4.0)
    loss = ((parts * balanced).sum(1) * weights).sum()
    gradients = torch.autograd.grad(loss, params)
    return (loss.detach(), *gradients)


class Chunk:
    def __init__(self, net, graphs, y, p, backend):
        self.batch = Batch.pack(graphs)
        b = self.batch
        device = b.v.device
        self.params = tuple(t for t in net.parameters() if t.requires_grad)
        self.weights = b.v.new_ones(len(y))
        energies, forces, stresses = zip(*y, strict=True)
        mask = b.v.new_tensor([s is not None for s in stresses])
        stress = None
        if any(s is not None for s in stresses):
            if b.volumes is None:
                raise ValueError("Molecular stress unsupported")
            stress = torch.stack(
                [s if s is not None else b.v.new_zeros(3, 3) for s in stresses]
            )
        targets = (b.v.new_tensor(energies), torch.cat(forces), stress, mask)
        sizes = b.v.new_tensor(b.sizes)
        scales = (p["energy_scale"], p["force_scale"], p["stress_scale"])

        def executor(cache):
            return lambda: _compute(
                net, cache, self.params, targets, sizes, scales, self.weights, p
            )

        self.probes = {}
        if backend == "auto" and device.type == "cuda":
            from compactops.native import library

            try:
                library()
            except (OSError, ValueError):
                backend = "torch"
            else:
                slow = prepare(net, b, "torch")
                fast = prepare(net, b, "cuda")
                baseline = executor(slow)
                candidate = executor(fast)
                for a, r in zip(candidate(), baseline(), strict=True):
                    torch.testing.assert_close(a, r, atol=1e-9, rtol=1e-9)
                self.probes = {
                    k: 1000 * _time(fn)
                    for k, fn in (("torch", baseline), ("cuda", candidate))
                }
                backend = (
                    "cuda"
                    if self.probes["cuda"] < 0.97 * self.probes["torch"]
                    else "torch"
                )
                self.cache = fast if backend == "cuda" else slow
        if not self.probes:
            self.cache = prepare(net, b, "torch" if backend == "auto" else backend)
        self.execute = executor(self.cache)
        self.capture = None

    def freeze(self):
        """Capture loss and parameter gradients only. AdamW and checkpoints stay eager."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                expected = self.execute()
        torch.cuda.current_stream().wait_stream(stream)
        self.capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.capture, stream=stream):
            self.outputs = self.execute()
        self.capture.replay()
        for a, r in zip(self.outputs, expected, strict=True):
            torch.testing.assert_close(a, r, atol=1e-9, rtol=1e-9)

    def backward(self, weights):
        self.weights.copy_(weights)
        if self.capture is None:
            loss, *grads = self.execute()
        else:
            self.capture.replay()
            loss, *grads = self.outputs
        for param, g in zip(self.params, grads, strict=True):
            # Clipping and the next graph replay must never overwrite each other.
            if param.grad is None:
                param.grad = g.clone()
            else:
                param.grad.add_(g)
        return loss.clone()


class PackedTrainer:
    def __init__(self, net, graphs, y, p):
        cfg = p["compactops"]
        self.groups = []
        self.bytes = 0
        size = cfg["batch_size"]
        if (cfg["backend"] == "cuda" or cfg["graph"]) and not net.grid.is_cuda:
            raise ValueError("CUDA operators or graph capture require CUDA training")
        # Eight-byte indices and FP64 values, including the packed inputs.
        k = len(net.centers) * (1 + int(net.spec["family"] != "radial"))
        required = 8 * sum(
            len(g["i"]) * (14 + 3 * k)
            + len(g["z"]) * (5 + net.n * k)
            + 2
            + int(g["volume"] is not None)
            for g in graphs
        )
        if required > cfg["cache_bytes"]:
            raise ValueError("Descriptor cache exceeds compactops.cache_bytes")
        for start in range(0, len(graphs), size):
            chunk = Chunk(
                net,
                graphs[start : start + size],
                y[start : start + size],
                p,
                cfg["backend"],
            )
            self.bytes += chunk.cache.size()
            if self.bytes > cfg["cache_bytes"]:
                raise ValueError("Descriptor cache exceeds compactops.cache_bytes")
            self.groups.append(chunk)
        if cfg["graph"]:
            for chunk in self.groups:
                chunk.freeze()
        self.report = dict(
            cache_bytes=self.bytes,
            graph=cfg["graph"],
            kernels=[g.cache.backend for g in self.groups],
            probe_ms=[g.probes for g in self.groups],
        )

    def backward(self, weights):
        values = self.groups[0].weights.new_tensor(weights)
        losses = []
        offset = 0
        for group in self.groups:
            end = offset + len(group.weights)
            if any(weights[offset:end]):
                losses.append(group.backward(values[offset:end]))
            offset = end
        total = torch.stack(losses).sum()
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        return total
