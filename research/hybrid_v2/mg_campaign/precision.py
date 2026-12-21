"""Static numerical screening. No DFT values, selection, or fitting."""

import sys
import time

import torch
import triton
from ion_model import graph
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..revisit.model import MG, ModularHybrid
from . import cells, engine, local
from .fit import model_path
from .mesh_cuda import FusedMesh, _stencil, compressed
from .plan import OUT


class Single(FusedMesh):
    """Single precision copy of precomputed constants for the diagnostic only."""

    def __init__(self, reference):
        for key, value in vars(reference).items():
            if torch.is_tensor(value) and torch.is_floating_point(value):
                value = value.float()
            setattr(self, key, value)

    def fused(self, stencil, y, kernel, final=False):
        idx, basis = stencil
        n = len(y)
        p = self.order
        if (
            not y.is_cuda
            or y.dtype != torch.float32
            or basis.dtype != y.dtype
            or p != 10
            or self.size >= 2**31
        ):
            raise ValueError("Unexpected single precision mesh")
        args = (self.shape[1], self.shape[2], p, triton.next_power_of_2(p**3))
        y = y.contiguous()
        rho = y.new_zeros(self.shape)
        out = torch.empty_like(y)
        gradient = y.new_empty((n, 3)) if final else None
        _stencil[(n,)](idx, basis, y, rho, None, None, *args, True, False)
        phi = torch.fft.irfftn(torch.fft.rfftn(rho) * kernel, s=self.shape).contiguous()
        _stencil[(n,)](idx, basis, y, phi, out, gradient, *args, False, final)
        return out, gradient


def diagonal(mesh, damp):
    return torch.cat(
        [
            torch.full_like(damp[:, None], 8.0),
            (mesh.penalty + damp)[:, None].expand(-1, 3),
        ],
        1,
    )


def correction(op, stencil, rhs, cost, iterations):
    r = rhs.float()
    inv = cost.float().reciprocal()
    direction = inv * r
    rz = (r * direction).sum()
    y = torch.zeros_like(r)
    for _ in range(iterations):
        image = (
            op.project(op.fused(stencil, direction, op.kernel)[0])
            + cost.float() * direction
        )
        step = rz / (direction * image).sum().clamp_min(1e-35)
        y = y + step * direction
        r = r - step * image
        v = inv * r
        next_rz = (r * v).sum()
        direction = v + (next_rz / rz.clamp_min(1e-35)) * direction
        rz = next_rz
    return y.double()


class Refined:
    """Apply FP32 corrections twice with a fresh double residual in between."""

    def __init__(self, operator, it):
        self.double = operator
        self.single = Single(operator)
        self.it = it

    def energy(self, x, damp, iterations):
        d = self.double
        with torch.no_grad():
            grid = compressed(d, x)
            low = (grid[0], grid[1].float())
            cost = diagonal(d, damp)
            y = torch.zeros_like(d.formal)
            for _ in range(2):
                rhs = -d.project(d.fused(grid, d.formal + y, d.kernel)[0]) - cost * y
                y = d.project(y + correction(self.single, low, rhs, cost, self.it))
        return d.energy(x, damp, 0, initial=y)


class Probe:
    def __init__(self, base, mode, path, it):
        self.base = base
        self.mode = mode
        self.it = it
        if mode == "single":
            calc = ModularHybrid(path, "cuda")
            calc.primary.float()
            calc.secondary.float()
            calc.like = calc.like.float()
            calc.params = [v.float() for v in calc.params]
            self.local = local.Local(calc, base.z)
            self.operator = Single(base.fast)
        elif mode == "mixed":
            self.operator = Refined(base.fast, it)
        elif mode == "double":
            self.operator = base.fast
        else:
            raise ValueError(mode)

    def predict(self, x, edges):
        if self.mode != "single":
            e, f, _, r = self.base.predict(x, edges, self.operator, self.base.steps)
            return e, f, r, None
        i, j, s = edges
        x = x.detach().float().requires_grad_()
        e, damp, _ = self.local.evaluate(x, self.base.cell.float(), i, j, s.float())
        response, y, r = self.operator.energy(x, damp, self.it)
        total = e + response
        f = -torch.autograd.grad(total, x)[0]
        return total.detach() + self.base.offset, f, r, y


def measure(probe, x, edges):
    for _ in range(3):
        probe.predict(x, edges)
    replay = torch.cuda.CUDAGraph()
    with torch.cuda.graph(replay, stream=torch.cuda.current_stream()):
        e, f, r, y = probe.predict(x, edges)
    replay.replay()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(30):
        replay.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000 / 30
    if y is not None:
        op = probe.base.fast
        _, damp, _ = probe.base.local.evaluate(x, probe.base.cell, *edges)
        residual = (
            op.project(
                op.fused(compressed(op, x), op.formal + y.double(), op.kernel)[0]
            )
            + diagonal(op, damp) * y.double()
        )
        true = float(residual.abs().max())
    else:
        true = float(r)
    return e.clone(), f.clone(), ms, float(r), true


def job(path, size):
    a = cells.initial(size)
    base = engine.Hybrid(path, a, size)
    x, _, _, *edges = graph(a, MG, cutoff=6.3, device="cuda")
    e0, f0 = base.reference(a)
    pilot = read(OUT / "convergence" / f"{size}.json")
    it = next(j for j, v in enumerate(pilot["residuals"]) if v <= 1e-6) + 1
    record = {}
    for mode in ("double", "mixed", "single"):
        e, f, ms, res, true = measure(Probe(base, mode, path, it), x, edges)
        de = abs(float(e) - float(e0)) / len(a)
        df = float((f - f0).norm(dim=1).amax())
        record[mode] = {
            "ms": ms,
            "iterations": base.steps
            if mode == "double"
            else it * (2 if mode == "mixed" else 1),
            "energy_per_atom": de,
            "max_vector": df,
            "reported_residual": res,
            "true_residual": true,
            "passed": de < 1e-7 and df < 1e-5 and true <= 1e-9,
        }
    print(size, record, flush=True)
    return record


def run(gpu, tag):
    folder = OUT / "precision" / tag
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    if sha256(path) != f["models"][f["primary"]]:
        raise ValueError("Model changed")
    write(
        folder / "plan.json",
        {
            "code": sha256(__file__),
            "gpu": gpu,
            "engine": sha256(engine.__file__),
            "model": sha256(path),
            "limits": [1e-7, 1e-5, 1e-9],
        },
    )
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        results = {}
        for size in cells.REPEATS:
            p = folder / f"{size}.json"
            if not p.exists():
                write(p, job(path, size))
            results[str(size)] = read(p)
        write(folder / "results.json", results)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
