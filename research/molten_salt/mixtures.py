"""Independent, unlabeled sampling trials for the next salt chemistries."""

import sys

import numpy as np
import torch
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read as read_atoms
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from melt import Frozen
from salt_common import MPA, MPA_HASH, OUT, lease, others, read, sha256, write
from salts import MATERIALS

ROOT = OUT.parent / "inputs-003"
TRIALS = OUT.parent / "sampling-001"


def edges(x, length, radius, minimum):
    """Minimum images plus any other images within a cubic cutoff."""
    if length <= np.sqrt(2) * radius:
        raise ValueError("Need a larger cell")
    v = x[None, :, :] - x[:, None, :]
    shifts = -np.rint(v / length)
    v += shifts * length
    d = (v * v).sum(2)
    np.fill_diagonal(d, np.inf)
    if not d.min() > minimum**2:
        raise ValueError("Close contact")
    ii, jj = np.where(d < radius**2)
    ij = [np.stack((ii, jj))]
    shift = [shifts[ii, jj]]
    # At length > sqrt(2) r, a second image can only differ along one axis.
    if length <= 2 * radius:
        for k in range(3):
            delta = length**2 - 2 * length * np.abs(v[:, :, k])
            i, j = np.where(d + delta < radius**2)
            s = shifts[i, j].copy()
            s[:, k] -= np.sign(v[i, j, k])
            ij.append(np.stack((i, j)))
            shift.append(s)
    return np.concatenate(ij, axis=1), np.concatenate(shift)


class MultiCell(Frozen):
    def __init__(self, a, calc, molecular):
        Calculator.__init__(self)
        self.ref = calc
        self.net = calc.models[0].eval().requires_grad_(False)
        self.batch = self.ref._atoms_to_batch(a).to_dict()
        self.radius = float(self.ref.r_max)
        self.minimum = 0.65 if molecular else 1.1
        self.capacity = int(max(50 * len(a), self.batch["edge_index"].shape[1] * 1.3))
        self.pos = torch.empty_like(self.batch["positions"])
        self.edge = torch.empty((2, self.capacity), device="cuda", dtype=torch.long)
        self.shift = torch.empty(
            (self.capacity, 3), device="cuda", dtype=self.pos.dtype
        )
        self.graph = None
        self.species = a.numbers.copy()
        self.length = a.cell[0, 0]
        self.check(a)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        a = self.atoms
        if (
            not np.array_equal(a.numbers, self.species)
            or not np.allclose(a.cell.array, np.eye(3) * self.length)
            or not a.pbc.all()
        ):
            raise ValueError("Changed layout")
        x = a.get_positions(wrap=True)
        ij, s = edges(x, self.length, self.radius, self.minimum)
        pad = self.capacity - len(s)
        if pad < 0:
            raise ValueError("Capacity exceeded")
        self.pos.copy_(torch.from_numpy(x))
        self.edge.copy_(torch.from_numpy(np.pad(ij, ((0, 0), (0, pad)))))
        self.shift.copy_(
            torch.from_numpy(np.vstack([s, np.tile([1.0, 0, 0], (pad, 1))]))
        )
        if self.graph is None:
            for _ in range(4):
                self.run()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.run()
        self.graph.replay()
        y = self.output.cpu().numpy().astype(float)
        if not np.isfinite(y).all() or abs(y[1:]).max() > 150:
            raise ValueError("Unsafe forces")
        self.results = {"energy": y[0], "forces": y[1:].reshape(-1, 3)}


def trial(mat, seed, calc, gpu, steps, preempt):
    src = ROOT / mat.name / str(8300 + mat.stage)
    manifest = read(src / "manifest.json")
    if manifest["split"] != "pool":
        raise ValueError("Reserved inputs cannot enter development")
    if sha256(src / "cell.extxyz") != manifest["geometry_sha256"]:
        raise ValueError("Changed cell")
    a = read_atoms(src / "cell.extxyz")
    folder = TRIALS / mat.name / str(seed)
    mol = mat.stage >= 5
    dt = 0.5 if mol else 1.0
    peak = mat.temperature if mol else 1800.0
    write(
        folder / "protocol.json",
        {
            "seed": seed,
            "source": manifest,
            "model": MPA_HASH,
            "code": sha256(__file__),
            "dt": dt,
        },
    )
    rng = np.random.default_rng(seed)
    path = folder / "state.json"
    n = 0
    if path.exists():
        rec = read(path)
        n = rec["step"]
        a.positions[:] = rec["x"]
        a.set_momenta(rec["p"])
        rng.bit_generator.state = rec["rng"]
    else:
        MaxwellBoltzmannDistribution(a, temperature_K=peak, rng=rng)
        Stationary(a)
    if n >= steps:
        return True
    m = MultiCell(a, calc, mol)
    a.calc = m
    dyn = Langevin(
        a,
        dt * units.fs,
        temperature_K=peak,
        friction=0.01 / units.fs,
        rng=rng,
        logfile=None,
    )
    while n < steps:
        if others(gpu) or (preempt and (OUT / "pilot/decision.json").exists()):
            return False
        rows = []
        for _ in range(10):
            t = peak + (mat.temperature - peak) * np.clip(
                ((n + 50) * dt - 5000) / 2000, 0.0, 1.0
            )
            dyn.set_temperature(temperature_K=t)
            dyn.run(50)
            n += 50
            temperature = a.get_temperature()
            if not 0.25 * mat.temperature < temperature < 2.75 * peak:
                raise ValueError("Temperature excursion")
            rows.append(
                {
                    "step": n,
                    "x": a.positions.tolist(),
                    "length": float(a.cell[0, 0]),
                    "T": float(temperature),
                    "E": float(a.get_potential_energy()),
                    "F": a.get_forces().tolist(),
                }
            )
        if n in (500, 5000, 10000, steps):
            m.check(a)
        write(folder / f"chunk-{n:05d}.json", rows, replace=True)
        write(
            path,
            {
                "step": n,
                "x": a.positions.tolist(),
                "p": a.get_momenta().tolist(),
                "rng": rng.bit_generator.state,
            },
            replace=True,
        )
        print(mat.name, n, round(temperature), flush=True)
    return True


if __name__ == "__main__":
    from mace.calculators import MACECalculator

    gpu = int(sys.argv[1])
    steps = int(sys.argv[2])
    if steps % 500 or steps < 500 or sha256(MPA) != MPA_HASH:
        raise ValueError("Invalid sampler request")
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        calc = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        for name in sys.argv[3:]:
            if name == "--yield":
                continue
            mat = next(m for m in MATERIALS if m.name == name)
            if not trial(
                mat,
                9400 + MATERIALS.index(mat),
                calc,
                gpu,
                steps,
                "--yield" in sys.argv,
            ):
                break
