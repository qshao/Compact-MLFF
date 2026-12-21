"""Use a smaller FFT only inside iterative refinement. Final operators stay FP64."""

import math
import sys

import torch
from ion_model import graph
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from . import cells, engine, precision
from .fit import model_path
from .mesh_cuda import COULOMB, compressed
from .plan import OUT


class Coarse:
    def __init__(self, base, resolution, iterations):
        if resolution not in (24, 28, 32):
            raise ValueError("Unvalidated response grid")
        self.double = base.fast
        self.it = iterations
        self.low = precision.Single(self.double)
        m = self.low
        m.shape = tuple(r * resolution for r in base.reps)
        m.size = math.prod(m.shape)
        c = base.cell
        m.step = c.new_tensor(m.shape) / c.diag()
        axes = torch.meshgrid(
            *[
                (torch.fft.rfftfreq if j == 2 else torch.fft.fftfreq)(
                    n, dtype=c.dtype, device=c.device
                )
                for j, n in enumerate(m.shape)
            ],
            indexing="ij",
        )
        k2 = 0
        window = 1
        support = True
        for i, t in enumerate(axes):
            n = (t * m.shape[i]).round()
            k2 = k2 + (n * 2 * math.pi / c[i, i]).square()
            window = window * torch.sinc(t).pow(2 * m.order)
            support = support & (n.abs() <= 10 * base.reps[i])
        m.kernel = (
            4
            * math.pi
            * m.size
            / c.det()
            * torch.exp(-0.5 * 1.1**2 * k2)
            / window
            / k2.clamp_min(1e-16)
            * (k2 > 0)
            * support
        ).float()
        # This auxiliary mesh has no formal kernel and is never an energy model.
        m.delta = None

    def energy(self, x, damp, iterations):
        d = self.double
        cost = precision.diagonal(d, damp)
        with torch.no_grad():
            fine = compressed(d, x)
            idx, b = compressed(self.low, x)
            low = (idx, b.float())
            y = torch.zeros_like(d.formal)
            for _ in range(2):
                rhs = -d.project(d.fused(fine, d.formal + y, d.kernel)[0]) - cost * y
                y = d.project(
                    y + precision.correction(self.low, low, rhs, cost, self.it)
                )
            total = d.formal + y
            potential, g = d.fused(fine, total, d.kernel, True)
            residual = (d.project(potential) + cost * y).abs().amax()
            correction, h = d.fused(fine, d.formal, d.delta, True)
            reciprocal = (total * potential).sum() + (d.formal * correction).sum()
        e = 0.5 * (reciprocal + (cost * y.square()).sum()) - d.selfterm
        return COULOMB * (e + ((x - x.detach()) * (g + h)).sum()), y, residual


def screen(path, size, iterations):
    a = cells.initial(size)
    base = engine.Hybrid(path, a, size)
    x, _, _, *edges = graph(a, engine.MG, cutoff=6.3, device="cuda")
    e0, f0 = base.reference(a)
    results = {}
    for resolution in (24, 28, 32):
        probe = precision.Probe(base, "mixed", path, iterations)
        probe.operator = Coarse(base, resolution, iterations)
        e, f, ms, _, true = precision.measure(probe, x, edges)
        de = abs(float(e) - float(e0)) / len(a)
        df = float((f - f0).norm(dim=1).amax())
        results[str(resolution)] = {
            "ms": ms,
            "iterations": iterations,
            "energy_per_atom": de,
            "max_vector": df,
            "true_residual": true,
            "passed": de < 1e-7 and df < 1e-5 and true <= 1e-9,
        }
        print(size, resolution, ms, true, df, flush=True)
    return results


def run(gpu, tag):
    folder = OUT / "coarse" / tag
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    source = OUT / "precision" / tag
    pilot = read(source / "results.json")
    if sha256(path) != f["models"][f["primary"]] or read(source / "plan.json")[
        "code"
    ] != sha256(precision.__file__):
        raise ValueError("Changed pilot")
    write(
        folder / "plan.json",
        {
            "code": sha256(__file__),
            "model": sha256(path),
            "gpu": gpu,
            "pilot": sha256(source / "results.json"),
            "grid": [24, 28, 32],
            "max_residual": 1e-9,
            "selection": "Smallest grid passing all static cases with at least 10x residual margin",
        },
    )
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        results = {}
        for size in cells.REPEATS:
            p = folder / f"{size}.json"
            if not p.exists():
                write(
                    p, screen(path, size, pilot[str(size)]["mixed"]["iterations"] // 2)
                )
            results[str(size)] = read(p)
        selected = next(
            (
                r
                for r in ("24", "28", "32")
                if all(
                    v[r]["passed"] and v[r]["true_residual"] <= 1e-10
                    for v in results.values()
                )
            ),
            None,
        )
        write(folder / "results.json", {"selected": selected, "sizes": results})
        print("Selected", selected)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
