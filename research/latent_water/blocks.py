"""NVE blocks with the framework integrator and resident force graph."""

import ctypes as ct
from pathlib import Path

import numpy as np
import torch


class Block:
    def __init__(self, force, skin):
        self.force = force
        self.skin = skin
        l = force.lmp
        self.dt = l.extract_global("dt")
        self.factor = l.extract_global("ftm2v")
        self.n = len(force.atoms)
        self.x = force.engine.x
        self.anchor = torch.empty_like(self.x)
        self.v = torch.empty_like(self.x)
        self.forces = self.x.new_empty((self.n, 12))
        types = l.numpy.extract_atom("type")[: self.n]
        self.mass = torch.as_tensor(l.numpy.extract_atom("mass")[types], device="cuda")
        self.state = self.x.new_empty(8)
        self.bad = torch.empty(1, dtype=torch.int32, device="cuda")
        self.kick = ct.CDLL(str(Path(__file__).with_name("resident.so"))).verlet
        self.kick.argtypes = [ct.c_int] * 2 + [ct.c_double] * 3 + [ct.c_void_p] * 8
        if (
            self.mass.dtype != torch.float64
            or self.mass.shape != (self.n,)
            or not self.x.is_contiguous()
        ):
            raise ValueError("Invalid Verlet input layout")
        self.steps = 0
        self.max_delta = 0.0
        # Capture both Verlet half steps around one force call.
        self.minimum = self.x.new_empty(())
        self.full_step = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(self.full_step, stream=stream):
            self.launch(1)
            self.energy, f, r = force.engine._force(self.x, force.engine.edges)
            self.forces[:, :3].copy_(f)
            self.minimum.copy_(torch.minimum(self.minimum, r))
            self.launch(2)

    def launch(self, mode):
        args = [
            self.x,
            self.v,
            self.mass,
            self.anchor,
            self.forces,
            self.state,
            self.bad,
        ]
        code = self.kick(
            self.n,
            mode,
            self.dt,
            self.factor,
            self.skin,
            *(x.data_ptr() for x in args),
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"Verlet launch failed {code}")

    def advance(self, count):
        # The previous LAMMPS boundary supplied the current list, positions and forces.
        engine = self.force.engine
        l = self.force.lmp
        vel = l.numpy.extract_atom("v")[: self.n]
        self.v.copy_(torch.from_numpy(vel))
        self.anchor.copy_(self.x)
        self.forces[:, :3].copy_(engine.output[1])
        self.launch(0)
        self.minimum.fill_(float("inf"))
        for _ in range(count):
            self.full_step.replay()
        self.launch(3)
        if (
            self.bad.item()
            or not float(self.minimum) >= 0.35
            or not torch.isfinite(self.v).all()
        ):
            raise RuntimeError(
                "Discard block: skin exhausted, overlap or nonfinite velocity"
            )
        pred = float(self.energy)
        l.numpy.extract_atom("x")[: self.n] = self.x.cpu().numpy()
        vel[:] = self.v.cpu().numpy()
        self.steps += count
        l.command(f"reset_timestep {self.steps}")
        l.command("run 0 post no")
        if self.force.error:
            raise self.force.error
        delta = abs(pred - self.force.last[0])
        if not np.isfinite(delta) or delta > 1.0e-8:
            raise RuntimeError("Boundary energy mismatch")
        self.max_delta = max(self.max_delta, delta)
