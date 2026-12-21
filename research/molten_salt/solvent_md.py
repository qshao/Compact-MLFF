"""Matched full LAMMPS and stationary force timings for molecular cells."""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from accelerated import Engine
from matched_md import MaceEngine

from molecule_model import Molecular
from salt_common import MPA_HASH, lease, others, read, sha256, write
from salt_md import Callback, FixedMesh, Teacher, measure, passes
from solvent import source
from solvent_fit import NAMES
from stages_qe import INDEX, STUDY, snapshot

REPS = {1: (1, 1, 1), 2: (2, 1, 1), 4: (2, 2, 1), 8: (2, 2, 2)}


def repeat(a, meta, count):
    b = a.repeat(REPS[count])
    nf = len(meta["formal_fragment_charges"])
    b.arrays["fragment"] += np.repeat(np.arange(count) * nf, len(a))
    bonds = [
        [i + len(a) * k, j + len(a) * k] for k in range(count) for i, j in meta["bonds"]
    ]
    return b, {
        **meta,
        "atoms": len(b),
        "bonds": bonds,
        "formal_fragment_charges": meta["formal_fragment_charges"] * count,
    }


class MolecularEngine(Engine):
    def __init__(self, model, x, cell, edges):
        self.model = copy.copy(model)
        self.model.kernel = type(model.kernel)()
        for k, v in vars(self.model).items():
            if isinstance(v, torch.Tensor):
                setattr(self.model, k, v.to(x.device))
        self.model.kernel.to(x.device)
        self.model.kernel.coulomb = FixedMesh(self.model.kernel.coulomb, cell)
        self.model.fixed_inverse = cell.inverse()
        self.cell = cell
        self.x = x.clone()
        self.edges = tuple(t.clone() for t in edges)
        self.replay = None

    def _force(self, x, edges):
        x = x.detach().requires_grad_()
        phi, b = self.model.columns(x, self.cell, *edges)
        e = phi @ self.model.w + b
        f = -torch.autograd.grad(e, x)[0]
        i, j, s = edges
        return e.detach(), f, (x[j] - x[i] + s @ self.cell).norm(dim=1).amin().detach()


class MolecularCallback(Callback):
    minimum = 0.65

    def build(self, edges):
        x = torch.tensor(self.atoms.positions, dtype=torch.double, device=self.target)
        cell = x.new_tensor(self.atoms.cell.array)
        if isinstance(self.calc, Teacher):
            return MaceEngine(self.calc, (x, cell, None, edges, None), "native")
        return MolecularEngine(self.calc, x, cell, edges)

    def reference(self, a):
        if isinstance(self.calc, Teacher):
            return super().reference(a)
        e, f = self.calc.predict(a)
        return e, torch.from_numpy(f)

    def extra(self):
        # Only replay the final, stationary force graph. Exclude integration,
        # list construction, host transfers, and the separate reference checks.
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            self.engine.replay.replay()
        torch.cuda.synchronize()
        return {
            "force_ms": 10 * (time.perf_counter() - start),
            "torch_peak_bytes": torch.cuda.max_memory_allocated(),
            "torch_reserved_peak_bytes": torch.cuda.max_memory_reserved(),
            "device": torch.cuda.get_device_name(),
        }


def run(gpu, name, count, baseline=False, steps=2000):
    if name not in NAMES:
        raise ValueError("Require a development system")
    seed = 9500 + INDEX[name]
    mat, _, meta, _ = source(name, seed)
    a = snapshot(name, seed, 30000)
    b, top = repeat(a, meta, count)
    folder = STUDY / f"ms{mat.stage}"
    if not baseline:
        fits = read(folder / "freeze.json")
        if fits["code"] != sha256(Path(__file__).with_name("molecule_model.py")):
            raise ValueError("Changed model")
        key = "joint" if mat.stage == 6 else name
        if not passes(read(folder / "validation.json")[name][key]):
            raise ValueError("Validation failed")
    for arm in ["mpa"] if baseline else ["mpa", key]:
        if others(gpu):
            raise SystemExit(75)
        dest = folder / "md" / name / f"{len(b)}-{steps}" / arm
        digest = MPA_HASH if arm == "mpa" else sha256(folder / "freeze.json")
        if (dest / "result.json").exists():
            old = read(dest / "result.json")
            if (
                old["gpu"] != gpu
                or old["checkpoint"] != digest
                or old["positions"] != sha256(dest / "positions.npz")
                or not old["stable"]
            ):
                raise ValueError("Rejected restart")
            continue
        if dest.exists():
            dest.rename(dest.with_name(f"{arm}-interrupted-{time.time_ns()}"))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if arm == "mpa":
            calc = Teacher(b)
        else:
            calc = Molecular(b, top)
            w = fits["models"][arm]["weights"]
            calc.w[: len(w)] = torch.tensor(w, dtype=torch.double)
        r = measure(dest, b, calc, steps, 0.5, mat.temperature, MolecularCallback)
        # Every saved frame must retain all periodic bond lengths.
        with np.load(dest / "positions.npz") as f:
            i, j = np.array(top["bonds"]).T

            def lengths(x, i=i, j=j):
                v = x[..., i, :] - x[..., j, :]
                L = b.cell.lengths()
                return np.linalg.norm(v - L * np.rint(v / L), axis=-1)

            ratio = lengths(f["positions"]) / lengths(b.positions)
        ok = bool(
            max(map(abs, r["delta_meV_atom"])) <= 2
            and ratio.min() > 0.65
            and ratio.max() < 1.35
        )
        r.update(
            checkpoint=digest,
            gpu=gpu,
            atoms=len(b),
            formula_units=mat.units * count,
            stable=ok,
            bond_range=[float(ratio.min()), float(ratio.max())],
        )
        if (
            arm != "mpa"
            and r["input_hash"] != read(dest.parent / "mpa/result.json")["input_hash"]
        ):
            raise ValueError("Mismatched input")
        write(dest / "result.json", r)
        print(name, len(b), arm, r["ms_step"], ok)
        if not ok:
            raise ValueError("Stability failure")
        del calc


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        for n in map(int, sys.argv[4:]):
            run(gpu, sys.argv[2], n, sys.argv[3] == "teacher")
