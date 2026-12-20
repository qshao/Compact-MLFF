"""Fixed-cell force inference. Stress and training stay on the reference model."""

import copy
from importlib.metadata import version
from math import sqrt

import torch
from compact_mlff.latent.model import distances
from torchpme.lib.kvectors import get_ns_mesh

from native import Assignment


class Mesh:
    def __init__(self, model, cell, mode):
        if version("torch-pme") != "0.6.0":
            raise ValueError("This adapter requires torch-pme 0.6.0")
        self.mode = mode
        self.groups = []
        rank = model.config.rank
        specs = [("charge", 1, 14.399645478), ("dispersion", rank, -1.0)]
        parts = []
        corrections = []
        self.interp = None
        for key, count, scale in specs:
            if key not in model.solvers:
                continue
            source = model.solvers[key]
            solver = type(source)(
                copy.deepcopy(source.potential),
                mesh_spacing=source.mesh_spacing,
                interpolation_nodes=source.interpolation_nodes,
            )
            ns = get_ns_mesh(cell, solver.mesh_spacing)
            if self.interp is None:
                self.ns = ns
                self.shape = tuple(ns.tolist())
                self.interp = solver.mesh_interpolator
                self.interp.update(cell, ns)
            if (
                not torch.equal(ns, self.ns)
                or solver.interpolation_nodes != 6
                or any(n & (n - 1) for n in self.shape)
            ):
                raise ValueError("Incompatible PME meshes")
            filt = solver.kspace_filter
            filt.update(cell, ns)
            self.groups.append((count, filt))
            parts.extend([filt._kfilter] * count)
            corrections.extend([solver.potential.self_contribution()] * count)
        self.factor = cell.new_tensor(
            [s for key, k, s in specs if key in model.solvers for _ in range(k)]
        )
        self.self_term = torch.stack(corrections)
        self.volume = cell.det()
        self.batch = copy.copy(self.groups[0][1])
        self.batch._kfilter = torch.stack(parts)

    def energy(self, x, params):
        # Symmetric quadratic form. The FFT adjoint equals the forward filter.
        if self.mode == "native":
            u = (self.ns * (x @ self.interp.inverse_cell)).contiguous()
            rho = Assignment.apply(u, params, self.interp, self.shape)
        else:
            self.interp.compute_weights(x)
            rho = self.interp.points_to_mesh(params)
        with torch.no_grad():
            if self.mode == "cached":
                chunks = rho.split([n for n, _ in self.groups])
                phi = torch.cat(
                    [op(piece) for (_, op), piece in zip(self.groups, chunks)]
                )
            else:
                phi = self.batch(rho)
        cross = (rho * phi).sum((1, 2, 3)) / self.volume
        # Correct the value for half-counting while retaining the full derivative.
        return (
            (
                cross
                - 0.5 * cross.detach()
                - 0.5 * self.self_term * params.square().sum(0)
            )
            * self.factor
        ).sum()


class Engine:
    """One fixed species order, cell and (for graph replay) edge capacity."""

    def __init__(self, model, frame, mode="batch"):
        if (
            mode not in ("cached", "batch", "native")
            or model.config.solver != "pme"
            or not model.solvers
        ):
            raise ValueError("Expected periodic latent PME")
        if any(t.dtype != torch.float64 for t in model.parameters()) or any(
            s.potential.smearing.dtype != torch.float64 for s in model.solvers.values()
        ):
            raise ValueError("Only FP64 checkpoints supported")
        self.model = model.requires_grad_(False).eval()
        x, cell, z, edges, _ = frame
        self.cell = cell.clone()
        self.z = z.clone()
        self.mesh = Mesh(model, self.cell, mode)
        self.x = x.clone()
        self.edges = tuple(v.clone() for v in edges)
        self.replay = None

    def _force(self, x, edges):
        m = self.model
        x = x.detach().requires_grad_()
        i, j, v, r = distances(x, self.cell, edges)
        # LAMMPS includes the Verlet skin. Saturate at the smooth cutoff.
        h, switch = m.encode(self.z, i, j, v, r.clamp_max(m.config.cutoff))
        e = m.energy(h).sum()
        if hasattr(m, "bonds"):
            e = e + m.bonds(self.z, i, j, v, r)
        fields = []
        if m.charge is not None:
            q = 0.5 * m.charge(h).tanh()
            fields.append(q - q.mean())
        if m.dispersion is not None:
            fields.append(
                torch.nn.functional.softplus(m.dispersion(h)) / sqrt(m.config.rank)
            )
        if m.repulsion is not None:
            a, b = m.repulsion(h).tanh().unbind(1)
            e = (
                e
                + 0.5
                * (
                    switch * torch.exp(4 + a[i] + a[j] - (5 + 0.5 * (b[i] + b[j])) * r)
                ).sum()
            )
        e = e + self.mesh.energy(x, torch.cat(fields, 1))
        f = -torch.autograd.grad(e, x)[0]
        return e.detach(), f.detach(), r.amin().detach()

    def capture(self):
        if not self.x.is_cuda or self.replay is not None:
            raise ValueError("Capture requires a fresh CUDA engine")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._force(self.x, self.edges)
        torch.cuda.current_stream().wait_stream(stream)
        self.replay = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.replay, stream=stream):
            self.output = self._force(self.x, self.edges)

    def update_edges(self, edges):
        for dst, src in zip(self.edges, edges, strict=True):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise ValueError("Graph capacity or dtype changed")
            dst.copy_(src)

    def step(self, x):
        if x.shape != self.x.shape or x.dtype != self.x.dtype:
            raise ValueError("Changed positions layout")
        if self.replay is None:
            return self._force(x, self.edges)
        self.x.copy_(x)
        self.replay.replay()
        return self.output

    def evaluate(self, frame):
        x, cell, z, edges, _ = frame
        if not torch.equal(self.cell, cell) or not torch.equal(self.z, z):
            raise ValueError("Rebuild engine for new cell or species order")
        if self.replay is None:
            e, f, _ = self._force(x, edges)
        else:
            self.update_edges(edges)
            e, f, _ = self.step(x)
            f = f.clone()
            e = e.clone()
        return e, f
