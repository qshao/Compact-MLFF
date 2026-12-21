"""Frozen MACE sampler for orthogonal cells with exact minimum-image edges."""

import sys
import time

import numpy as np
import torch
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from salt_common import (
    BRANCHES,
    MPA,
    MPA_HASH,
    OUT,
    L,
    crystal,
    deadline,
    lease,
    others,
    read,
    sha256,
    start,
    write,
)


def neighbors(x, box, radius):
    if box <= 2 * radius:
        raise ValueError("Cell too small")
    v = x[None, :, :] - x[:, None, :]
    s = -np.rint(v / box)
    d = np.linalg.norm(v + s * box, axis=-1)
    np.fill_diagonal(d, np.inf)
    if not d.min() > 0.9:
        raise ValueError("Collision")
    i, j = np.where(d < radius)
    return np.stack([i, j]), s[i, j]


class Frozen(Calculator):
    implemented_properties = ("energy", "forces")

    def __init__(self, a):
        super().__init__()
        from mace.calculators import MACECalculator

        if sha256(MPA) != MPA_HASH:
            raise ValueError("Wrong model")
        self.ref = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        self.net = self.ref.models[0].eval().requires_grad_(False)
        self.batch = self.ref._atoms_to_batch(a).to_dict()
        self.radius = float(self.ref.r_max)
        self.capacity = 40 * len(a)
        self.pos = torch.empty_like(self.batch["positions"])
        self.edge = torch.empty((2, self.capacity), device="cuda", dtype=torch.long)
        self.shift = torch.empty(
            (self.capacity, 3), device="cuda", dtype=self.pos.dtype
        )
        self.graph = None
        self.species = a.numbers.copy()
        self.check(a)

    def run(self):
        y = self.net(
            dict(
                self.batch,
                positions=self.pos.detach(),
                edge_index=self.edge,
                unit_shifts=self.shift,
                shifts=self.shift @ self.batch["cell"].reshape(3, 3),
            ),
            training=False,
            compute_stress=False,
        )
        return torch.cat((y["energy"].reshape(1), y["forces"].flatten())).detach()

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        length = a.cell[0, 0]
        if (
            not np.array_equal(self.species, a.numbers)
            or not np.allclose(a.cell.array, np.eye(3) * length)
            or not a.pbc.all()
        ):
            raise ValueError("Unexpected salt layout")
        x = a.get_positions(wrap=True)
        ij, s = neighbors(x, length, self.radius)
        pad = self.capacity - len(s)
        if pad < 0:
            raise ValueError("Capacity exceeded")
        self.pos.copy_(torch.from_numpy(x))
        self.edge.copy_(torch.from_numpy(np.pad(ij, ((0, 0), (0, pad)))))
        self.shift.copy_(
            torch.from_numpy(np.vstack([s, np.tile([1.0, 0, 0], (pad, 1))]))
        )
        self.batch["cell"].copy_(
            torch.from_numpy(a.cell.array).reshape_as(self.batch["cell"])
        )
        if self.graph is None:
            for _ in range(4):
                self.run()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.run()
        self.graph.replay()
        y = self.output.cpu().numpy().astype(float)
        if not np.isfinite(y).all() or np.abs(y[1:]).max() > 150:
            raise ValueError("Unsafe force")
        self.results = {"energy": y[0], "forces": y[1:].reshape(-1, 3)}

    def check(self, a):
        b = a.copy()
        b.wrap()
        b.calc = self.ref
        self.calculate(b)
        de = abs(b.get_potential_energy() - self.results["energy"]) / len(a)
        df = np.abs(b.get_forces() - self.results["forces"]).max()
        print("MACE parity", de, df)
        if de > 5e-5 or df > 0.001:
            raise ValueError("MACE replay failed")
        return [float(de), float(df)]


def branch(seed, model, gpu, limit):
    root = OUT / "md" / str(seed)
    target, scale = BRANCHES[seed]
    rng = np.random.default_rng(seed)
    a = crystal()
    a.calc = model
    write(
        root / "protocol.json",
        {
            "seed": seed,
            "target": target,
            "scale": scale,
            "model": MPA_HASH,
            "code": sha256(__file__),
            "cutoff": model.radius,
        },
    )
    MaxwellBoltzmannDistribution(a, temperature_K=1800, rng=rng)
    Stationary(a)
    checkpoint = root / "state.json"
    step = 0
    if checkpoint.exists():
        state = read(checkpoint)
        step = state["step"]
        a.cell = np.eye(3) * state["length"]
        a.positions[:] = state["x"]
        a.set_momenta(state["p"])
        rng.bit_generator.state = state["rng"]
        model.check(a)
    dyn = Langevin(
        a,
        units.fs,
        temperature_K=1800,
        friction=0.01 / units.fs,
        rng=rng,
        fixcm=True,
        logfile=None,
    )
    while step < min(20000, limit):
        if deadline() < time.time() + 90 or others(gpu):
            raise SystemExit(75)
        begin = time.monotonic()
        rows = []
        for _ in range(10):
            frac = np.clip((step + 50 - 5000) / 2000, 0, 1)
            temp = 1800 + frac * (target - 1800)
            dyn.set_temperature(temperature_K=temp)
            if 5000 <= step < 7000:
                a.set_cell(np.eye(3) * L * scale ** (-frac / 3), scale_atoms=True)
            dyn.run(50)
            step += 50
            t = a.get_temperature()
            if not 100 < t < 5000:
                raise ValueError("Temperature excursion")
            rows.append(
                {
                    "step": step,
                    "x": a.positions.tolist(),
                    "length": float(a.cell[0, 0]),
                    "T": float(t),
                    "E": float(a.get_potential_energy()),
                    "F": a.get_forces().tolist(),
                }
            )
        if step in (500, 5000, 7000, 10000, 20000):
            write(root / f"parity-{step}.json", model.check(a), replace=True)
        if step == 10000:
            b = a.copy()
            b.calc = model
            nve = VelocityVerlet(b, units.fs)
            e0 = b.get_total_energy()
            delta = []
            for _ in range(10):
                nve.run(10)
                delta.append((b.get_total_energy() - e0) * 1000 / len(b))
            write(root / "nve.json", delta, replace=True)
            if max(map(abs, delta)) > 2:
                raise ValueError("Check timestep")
        write(root / f"chunk-{step:05d}.json", rows, replace=True)
        write(
            checkpoint,
            {
                "step": step,
                "x": a.positions.tolist(),
                "length": float(a.cell[0, 0]),
                "p": a.get_momenta().tolist(),
                "rng": rng.bit_generator.state,
            },
            replace=True,
        )
        print(seed, step, round(t), round(time.monotonic() - begin, 2), flush=True)
    if step == 20000:
        write(
            root / "complete.json",
            {p.name: sha256(p) for p in sorted(root.glob("chunk-*.json"))},
        )


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    start()
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        model = Frozen(crystal())
        for seed in map(int, sys.argv[3:]):
            branch(seed, model, gpu, int(sys.argv[2]))
