"""Nonreactive dry solvent trials with topology checks and restartable production."""

import sys

import numpy as np
import torch
from ase import units
from ase.io import read as load
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE

from liquid import distances, material_paths
from mixtures import MultiCell
from salt_common import MPA, MPA_HASH, lease, others, read, sha256, write
from salts import MATERIALS


class Topology:
    def __init__(self, a, record):
        self.L = a.cell[0, 0]
        self.f = a.arrays["fragment"]
        self.q = np.array(record["formal_fragment_charges"])
        self.z = a.numbers
        self.i, self.j = np.array(record["bonds"]).T
        self.d0 = distances(a.positions, self.L)[self.i, self.j]
        self.inter = self.f[:, None] != self.f[None, :]
        self.polar = []
        for i, j in zip(self.i, self.j, strict=True):
            if self.z[j] == 1 and self.z[i] in (7, 8):
                self.polar.append((i, j))
            if self.z[i] == 1 and self.z[j] in (7, 8):
                self.polar.append((j, i))
        self.accept = np.flatnonzero(np.isin(self.z, [8, 17, 9]))
        self.natoms = np.bincount(self.f)
        self.fragments = [np.flatnonzero(self.f == k) for k in range(len(self.q))]
        self.mass = a.get_masses()
        self.ions = [self.q[self.f] == c for c in (1, -1)]
        self.valence = np.zeros_like(self.inter)
        self.valence[self.i, self.j] = True
        self.valence |= self.valence.T.copy()
        self.near = ~self.valence & ~np.eye(len(a), dtype=bool)
        self.H = self.z == 1
        self.ref = a.copy()
        if (
            len(self.q) != len(self.natoms)
            or self.q.sum()
            or np.any(self.inter[self.i, self.j])
        ):
            raise ValueError("Invalid fragment topology")
        self.check(a.positions)

    def check(self, x):
        d = distances(x, self.L)
        ratio = d[self.i, self.j] / self.d0
        if (
            not np.isfinite(d).all()
            or ratio.min() < 0.65
            or ratio.max() > 1.35
            or d[self.inter].min() < 1.05
            or d[self.near & self.H[:, None]].min() < 1.12
        ):
            raise ValueError(
                f"Connectivity or contact failure, bond ratio {ratio.min()} to {ratio.max()}"
            )
        # Monitor new heavy-atom bonds and any proton that changes its nearest partner.
        if d[self.inter & ~self.H[:, None] & ~self.H[None, :]].min() < 1.65:
            raise ValueError("Interfragment heavy-atom collision")
        donors = np.where(self.H[:, None] & self.valence)
        if np.any(d[donors] > np.where(self.near, d, np.inf)[self.H].min(1)):
            raise ValueError("Changed H partner")
        return d

    def center(self, x):
        out = []
        for ids in self.fragments:
            dx = x[ids] - x[ids[0]]
            dx -= self.L * np.rint(dx / self.L)
            out.append(x[ids[0]] + np.average(dx, weights=self.mass[ids], axis=0))
        return np.array(out)

    def motifs(self, x):
        d = self.check(x)
        active = []
        for i, h in self.polar:
            for j in self.accept:
                if not self.inter[i, j] or d[h, j] > (2.8 if self.z[j] == 17 else 2.4):
                    continue
                u = x[i] - x[h]
                v = x[j] - x[h]
                u -= self.L * np.rint(u / self.L)
                v -= self.L * np.rint(v / self.L)
                if u @ v < -0.70710678 * d[i, h] * d[h, j]:
                    active.append([int(i), int(h), int(j)])
        closest = d[np.ix_(*self.ions)].min()
        b = self.ref.copy()
        b.positions[:] = x
        torsions = []
        for k in np.flatnonzero(self.q == 1):
            ids = self.fragments[k]
            quartet = {21: (1, 4, 5, 6), 19: (0, 1, 2, 3), 25: (0, 1, 2, 3)}[len(ids)]
            torsions.append(float(b.get_dihedral(*ids[list(quartet)], mic=True)))
        return {
            "hb": active,
            "min_ion": float(closest),
            "torsions": torsions,
            "bond_range": [
                float(v) for v in np.percentile(d[self.i, self.j] / self.d0, [0, 100])
            ],
        }


def source(name, seed):
    mat = next(m for m in MATERIALS if m.name == name and m.stage >= 5)
    if mat.split != "pool":
        from ionic_blind import verify

        verify()
    index = MATERIALS.index(mat)
    if seed not in (9400 + index, 9500 + index):
        raise ValueError("Unregistered solvent seed")
    src = material_paths(name, seed)[0]
    meta = read(src / "manifest.json")
    if (
        sha256(src / "cell.extxyz") != meta["geometry_sha256"]
        or meta["split"] != mat.split
    ):
        raise ValueError("Invalid source")
    a = load(src / "cell.extxyz")
    return mat, a, meta, Topology(a, meta)


def run(name, seed, gpu, calc, steps):
    mat, a, meta, top = source(name, seed)
    dest = material_paths(name, seed)[1]
    write(
        dest / "protocol.json",
        {
            "source": meta,
            "seed": seed,
            "dt": 0.5,
            "model": MPA_HASH,
            "code": sha256(__file__),
        },
    )
    state = dest / "state.json"
    rng = np.random.default_rng(seed)
    n = 0
    if state.exists():
        rec = read(state)
        n = rec["step"]
        a.positions[:] = rec["x"]
        a.set_momenta(rec["p"])
        rng.bit_generator.state = rec["rng"]
        top.check(a.positions)
    if n >= steps:
        return
    m = MultiCell(a, calc, True)
    a.calc = m
    if n == 0:
        # Resolve packing stress without changing the box or constraining any bond.
        opt = FIRE(a, maxstep=0.025, logfile=None)
        opt.attach(lambda: top.check(a.positions), interval=5)
        if not opt.run(fmax=0.45, steps=500):
            raise ValueError("Unrelaxed packing")
        top.check(a.positions)
        print(name, "relaxed", opt.nsteps, flush=True)
        MaxwellBoltzmannDistribution(a, temperature_K=mat.temperature, rng=rng)
        Stationary(a)
    dyn = Langevin(
        a,
        0.5 * units.fs,
        temperature_K=mat.temperature,
        friction=0.01 / units.fs,
        rng=rng,
        logfile=None,
    )
    dyn.attach(lambda: top.check(a.positions), interval=10)
    while n < steps:
        if others(gpu):
            raise SystemExit(75)
        rows = []
        for _ in range(10):
            dyn.run(50)
            n += 50
            T = a.get_temperature()
            if not 0.35 * mat.temperature < T < 2.5 * mat.temperature:
                raise ValueError("Temperature excursion")
            rows.append(
                {
                    "step": n,
                    "x": a.positions.tolist(),
                    "length": float(a.cell[0, 0]),
                    "T": float(T),
                    "E": float(a.get_potential_energy()),
                    "F": a.get_forces().tolist(),
                    "motifs": top.motifs(a.positions),
                }
            )
        if n in (500, 5000, 10000, steps):
            m.check(a)
        write(dest / f"chunk-{n:05d}.json", rows, replace=True)
        write(
            state,
            {
                "step": n,
                "x": a.positions.tolist(),
                "p": a.get_momenta().tolist(),
                "rng": rng.bit_generator.state,
            },
            replace=True,
        )
        print(name, seed, n, round(T), flush=True)


if __name__ == "__main__":
    from mace.calculators import MACECalculator

    gpu = int(sys.argv[1])
    steps = int(sys.argv[2])
    if steps < 500 or steps % 500 or sha256(MPA) != MPA_HASH:
        raise ValueError("Invalid request")
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        calc = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        for name in sys.argv[3:]:
            i = next(i for i, m in enumerate(MATERIALS) if m.name == name)
            for offset in (9400, 9500):
                run(name, offset + i, gpu, calc, steps)
