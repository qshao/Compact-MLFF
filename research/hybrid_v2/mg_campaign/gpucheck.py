"""Require agreement of the CUDA solver with independent numerical paths."""

import sys
import time

import torch
from ion_model import graph
from salt_common import lease

from compact_mlff.study.storage import read, sha256, write

from ..revisit.model import MG, ModularHybrid
from . import cells, engine, local, mesh_cuda
from .fit import model_path
from .plan import OUT, atoms


def validate(path, a, size, reference=None):
    calc = engine.Hybrid(path, a, size)
    x, _, _, *edges = graph(a, MG, cutoff=6.3, device="cuda")
    runner = engine.Captured(calc, a, edges)
    runner.capture()
    e, f, _ = runner.step(x)
    if reference is None:
        e0, f0 = calc.reference(a)
    else:
        e0, f0 = reference
    de = abs(float(e) - float(e0)) / len(a)
    df = float((f - f0).norm(dim=1).max())
    net = float(f.sum(0).norm())
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(30):
        runner.step(x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000 / 30
    res = float(runner.max_residual)
    if not (de < 1e-7 and df < 1e-5 and res < 1e-9):
        raise ValueError(("Mismatch", size, de, df, res))
    return {
        "size": size,
        "energy_per_atom": de,
        "max_vector": df,
        "net": net,
        "max_residual": res,
        "steps": calc.steps,
        "static_ms": ms,
    }


def exact(path, a):
    a = a.copy()
    a.info.clear()
    a.calc = ModularHybrid(path, "cuda", True)
    return a.get_potential_energy(), torch.as_tensor(a.get_forces(), device="cuda")


def run(gpu, tag):
    f = read(OUT / "freeze.json")
    path = model_path(f["primary"])
    folder = OUT / "gpucheck" / tag
    if sha256(path) != f["models"][f["primary"]]:
        raise ValueError("Changed model")
    identity = {
        "model": sha256(path),
        "code": sha256(__file__),
        "mesh_cuda": sha256(mesh_cuda.__file__),
        "local": sha256(local.__file__),
        "engine": sha256(engine.__file__),
        "gpu": gpu,
        "torch": str(torch.__version__),
    }
    write(folder / "identity.json", identity)
    results = {}
    with lease(gpu):
        a = cells.initial(32, False)
        e0, f0 = exact(path, a)
        r = read(OUT / "training.json", f["training"])["rows"][1]
        stress = atoms(r)
        results["compressed"] = validate(path, stress, 32, exact(path, stress))
        print("Compressed", results["compressed"])
        for size in cells.REPEATS:
            target = folder / f"{size}.json"
            if not target.exists():
                factor = size // 32
                ref = e0 * factor, f0.repeat(factor, 1)
                replicated = validate(path, cells.initial(size, False), size, ref)
                perturbed = validate(path, cells.initial(size), size)
                write(target, {"replicated": replicated, "displaced": perturbed})
            results[str(size)] = read(target)
            print(size, results[str(size)], flush=True)
    write(folder / "results.json", {"identity": identity, "results": results})


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
