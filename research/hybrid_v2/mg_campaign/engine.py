"""Fixed-cell callback and independently rebuilt inference checks for LAMMPS."""

import numpy as np
import torch
from accelerated import Engine
from ion_model import graph
from salt_md import Callback, Teacher

from compact_mlff.study.storage import read, sha256

from ..revisit.model import MG, ModularHybrid
from . import cells, local, mesh, mesh_cuda
from .parity import ORDER, RESOLUTION
from .plan import OUT


class Hybrid:
    cutoff = 5.8

    def __init__(self, path, a, size):
        self.calc = ModularHybrid(path, "cuda")
        self.reps = cells.REPEATS[size]
        self.z = torch.as_tensor((a.numbers == 17).astype(np.int64), device="cuda")
        self.local = local.Local(self.calc, self.z)
        self.cell = torch.tensor(a.cell.array, dtype=torch.double, device="cuda")
        self.offset = self.calc.fit["offset"] * len(a)
        rec = read(OUT / "convergence" / f"{size}.json")
        if (
            rec["cells"] != sha256(cells.__file__)
            or rec["mesh"] != sha256(mesh.__file__)
            or rec["grid"] != RESOLUTION
            or rec["order"] != ORDER
            or rec["size"] != size
            or rec["true"] > 1e-11
        ):
            raise ValueError("Invalid convergence pilot")
        self.steps = rec["steps"] + 2
        self.fast = self.operator(mesh_cuda.FusedMesh, RESOLUTION, ORDER)

    def operator(self, cls, resolution, order):
        return cls(
            self.cell,
            self.z,
            self.local.q,
            self.calc.params[2][self.z],
            self.reps,
            resolution,
            order,
        )

    def predict(self, x, edges, operator, steps):
        x = x.detach().requires_grad_()
        e, damp, minimum = self.local.evaluate(x, self.cell, *edges)
        response, _, res = operator.energy(x, damp, steps)
        total = e + response
        f = -torch.autograd.grad(total, x)[0]
        return total.detach() + self.offset, f, minimum.detach(), res

    def reference(self, a):
        x, cell, z, *edges = graph(a, MG, device="cuda")
        if not torch.equal(z, self.z) or not torch.allclose(
            cell, self.cell, atol=1e-10, rtol=0
        ):
            raise ValueError("Changed layout")
        ref = self.operator(mesh.Mesh, 48, 12)
        e, f, _, res = self.predict(x, edges, ref, self.steps + 5)
        if not float(res) < 1e-9:
            raise ValueError("Unconverged reference response")
        return e, f


class Captured(Engine):
    def __init__(self, model, atoms, edges):
        self.model = model
        self.x = model.cell.new_tensor(atoms.positions)
        self.edges = tuple(v.clone() for v in edges)
        self.replay = None
        self.max_residual = self.x.new_zeros(())

    def _force(self, x, edges):
        e, f, r, res = self.model.predict(x, edges, self.model.fast, self.model.steps)
        self.max_residual.copy_(torch.maximum(self.max_residual, res))
        safe = (res <= 1e-9) & torch.isfinite(res)
        return torch.where(safe, e, float("nan")), f, r


class Matched(Callback):
    def build(self, edges):
        if isinstance(self.calc, Teacher):
            # Teacher has no ionic graph dependency. Only cell and coordinates
            # are needed here, so avoid the NaCl species mapping in Callback.
            from matched_md import MaceEngine

            x = self.calc.batch["positions"].new_tensor(self.atoms.positions)
            c = x.new_tensor(self.atoms.cell.array)
            return MaceEngine(self.calc, (x, c, None, edges, None), "native")
        return Captured(self.calc, self.atoms, edges)

    def check(self):
        if self.error:
            raise self.error
        a = self.atoms.copy()
        a.positions[:] = self.lmp.numpy.extract_atom("x")[: len(a)]
        if isinstance(self.calc, Teacher):
            e, f = self.reference(a)
            limits = (1e-7, 1e-7, 1e-7)
        else:
            e, f = self.calc.reference(a)
            limits = (1e-7, 1e-5, 1e-7)
        delta = (
            abs(float(e) - self.last[0]) / len(a),
            float(
                np.linalg.norm(
                    f.cpu().numpy() - self.last[2:].reshape(-1, 3), axis=1
                ).max()
            ),
            abs(self.lmp.get_thermo("pe") - self.last[0]),
        )
        if not all(v < t for v, t in zip(delta, limits, strict=True)):
            raise ValueError(("Reference mismatch", delta))
        self.checks.append(delta)
