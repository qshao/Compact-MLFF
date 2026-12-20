"""One-rank fixed-cell LAMMPS NVE with a graph-resident force evaluator."""

import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase.io.lammpsdata import write_lammps_data
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.neighborlist import neighbor_list
from compact_mlff.latent import graph
from compact_mlff.latent.model import distances
from compact_mlff.physics.water import validate_molecules, validate_water
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import write

from accelerated import Engine
from common import load


def local_topology(atoms):
    """Check the starting water geometry without a dense all-pairs matrix."""
    validate_water(atoms)
    # Valid O-H bonds end at 1.6 A. All possible ambiguous competitors
    # must lie within another 0.15 A. Deduplicate periodic images by atom.
    candidates = {int(h): {} for h in np.flatnonzero(atoms.numbers == 1)}
    groups = {int(o): [] for o in np.flatnonzero(atoms.numbers == 8)}
    ii, jj, dd = neighbor_list("ijd", atoms, {(1, 8): 1.76})
    for h, o, d in zip(ii, jj, dd, strict=True):
        if h in candidates:
            near = candidates[h]
            near[o] = min(d, near.get(o, np.inf))
    for h, near in candidates.items():
        ranked = sorted((d, o) for o, d in near.items())
        if not ranked or ranked[0][0] > 1.6:
            raise ValueError("Missing O-H bond")
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.15:
            raise ValueError("Ambiguous O-H assignment")
        groups[ranked[0][1]].append(h)
    if any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Expected two hydrogens per oxygen")
    topology = tuple((o, *pair) for o, pair in groups.items())
    validate_molecules(atoms, topology)
    return topology


class Force:
    def __init__(self, lmp, calc, atoms, target, mode):
        self.lmp = lmp
        self.atoms = atoms
        self.calc = calc
        self.target = target
        self.mode = mode
        self.engine = None
        self.error = None
        self.rebuilds = 0
        self.calls = 0
        self.checks = []
        self.monitor = None

    def edges(self, x, ids):
        l = self.lmp
        n = len(x)
        idx = l.find_pair_neighlist("zero")
        if idx < 0:
            raise RuntimeError("LAMMPS zero list missing")
        rows = list(l.numpy.get_neighlist(idx))
        if len(rows) != n:
            raise ValueError("Incomplete full neighbor list")
        i = np.repeat([row[0] for row in rows], [len(row[1]) for row in rows])
        j = np.concatenate([row[1] for row in rows]) & 0x3FFFFFFF
        count = l.extract_setting("nall")
        tags = l.numpy.extract_atom("id", nelem=count)
        xyz = l.numpy.extract_atom("x", nelem=count)
        owner = np.empty(n + 1, dtype=np.int64)
        owner[ids] = np.arange(n)
        dest = owner[tags[j]]
        delta = xyz[j] - x[dest]
        shifts = np.rint(delta @ np.linalg.inv(self.atoms.cell.array))
        if np.max(abs(delta - shifts @ self.atoms.cell.array)) > 1.0e-8:
            raise ValueError("Invalid ghost translation")
        # Pad with a self image outside the cutoff. No truncation.
        if self.engine is None:
            self.capacity = int(len(i) * 1.15) + 128
        pad = self.capacity - len(i)
        if pad < 0:
            raise OverflowError("LAMMPS graph capacity exceeded")
        return tuple(
            torch.as_tensor(v, device=self.target)
            for v in [
                np.pad(i, (0, pad)),
                np.pad(dest, (0, pad)),
                np.vstack((shifts, np.tile([1.0, 0.0, 0.0], (pad, 1)))),
            ]
        )

    def __call__(self, caller, step, n, ids, x, f):
        try:
            if self.error:
                raise self.error
            if n != len(self.atoms) or not np.array_equal(ids, np.arange(1, n + 1)):
                raise ValueError("Requires one rank and stable atom order")
            if self.engine is None or self.lmp.extract_setting("neigh_ago") == 0:
                edges = self.edges(x, ids)
                self.rebuilds += 1
                if self.engine is None:
                    self.atoms.positions[:] = x
                    g = graph(self.atoms, self.calc.model.config, self.target)
                    self.engine = getattr(self.calc, "engine_factory", Engine)(
                        self.calc.model,
                        (*g[:3], edges, None),
                        "native" if self.target == "cuda" else "batch",
                    )
                    if self.mode in ("graph", "resident"):
                        self.engine.capture()
                else:
                    self.engine.update_edges(edges)
            X = torch.as_tensor(x, device=self.target)
            if self.mode == "reference":
                eng = self.engine
                radius = distances(X, eng.cell, eng.edges)[3]
                mask = radius < self.calc.model.config.cutoff
                subset = tuple(arr[mask] for arr in eng.edges)
                e, F, _ = self.calc.model.predict((X, eng.cell, eng.z, subset, None))
                e = e.detach()
                r = radius.min()
            else:
                e, F, r = self.engine.step(X)
            vals = torch.cat([e.view(1), r.view(1), F.flatten()]).cpu().numpy()
            if not np.isfinite(vals).all() or vals[1] < 0.35:
                raise ValueError("Unsafe step")
            if self.monitor is not None:
                self.monitor(step, x, vals)
            self.calls += 1
            f[:] = vals[2:].reshape(-1, 3)
            self.last = vals
            self.lmp.fix_external_set_energy_global(
                "network", float(vals[0] + n * self.calc.offset)
            )
        except Exception as exc:
            self.error = exc
            f.fill(0.0)
            self.lmp.force_timeout()

    def check(self):
        if self.error:
            raise self.error
        a = self.atoms.copy()
        a.positions[:] = self.lmp.numpy.extract_atom("x")[: len(a)]
        g = graph(a, self.calc.model.config, self.target)
        e, f, _ = self.calc.model.predict(g)
        de = abs(float(e.detach()) - self.last[0])
        df = float(np.max(abs(f.cpu().numpy().ravel() - self.last[2:])))
        pe = abs(self.lmp.get_thermo("pe") - self.last[0] - self.calc.offset * len(a))
        self.checks.append([float(de), df, float(pe)])
        if not (de < 1e-8 and df < 1e-8 and pe < 1e-8):
            raise RuntimeError(self.checks)
        return a


@contextmanager
def session(folder, mode, skin, target, calc, frame, monitor=None):
    from lammps import lammps

    a = frame.copy()
    a.wrap()
    if (
        np.linalg.norm(np.triu(a.cell.array, 1)) > 1.0e-12
        or np.linalg.norm(a.cell[0]) <= calc.model.config.cutoff
    ):
        raise ValueError("Restricted triclinic input required")
    topology = local_topology(a)
    MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(37123))
    Stationary(a)
    folder.mkdir(parents=True, exist_ok=False)
    with open(folder / "water.data", "w") as fd:
        write_lammps_data(fd, a, masses=True, velocities=True, force_skew=True)
    l = lammps(cmdargs=["-log", str(folder / "log.lammps"), "-screen", "none"])
    try:
        l.commands_string(f"""units metal
atom_style atomic
atom_modify sort 0 0.0
read_data {folder}/water.data
pair_style zero {calc.model.config.cutoff} full
pair_coeff * *
neighbor {skin} bin
neigh_modify every 1 delay 0 check yes
fix network all external pf/callback 1 1
fix_modify network energy yes
fix integrate all nve
timestep 0.00025
thermo_style custom step temp pe ke etotal
thermo 100
""")
        force = Force(l, calc, a, target, mode)
        force.monitor = monitor
        l.set_fix_external_callback("network", force)
        l.command("run 0")
        force.check()
        yield l, force, a, topology
    finally:
        l.close()


def run(folder, mode, steps=20):
    from blocks import Block

    if mode not in ("reference", "cpu", "eager", "graph", "resident") or steps < 1:
        raise ValueError("Invalid benchmark mode or length")
    skin = 1.5 if mode == "resident" else 0.25
    target = "cpu" if mode == "cpu" else "cuda"
    calc, frames = load(target)
    with session(folder, mode, skin, target, calc, frames[0]) as (
        l,
        force,
        a,
        topology,
    ):
        initial = l.get_thermo("etotal")
        block = Block(force, skin) if mode == "resident" else None

        def advance(count):
            if block:
                block.advance(count)
            else:
                l.command(f"run {count} pre no post no")

        advance(2)
        force.check()
        times = []
        for _ in range(3):
            start = perf_counter()
            advance(steps)
            times.append(perf_counter() - start)
            end = force.check()
        if force.calls != (5 if block else 3 + 3 * steps):
            raise RuntimeError("Wrong callback count")
        result = dict(
            boundary_delta=block.max_delta if block else None,
            version=l.version(),
            mode=mode,
            steps=steps,
            times=times,
            steps_s=3 * steps / sum(times),
            calls=force.calls,
            rebuilds=force.rebuilds,
            checks=force.checks,
            temperature=l.get_thermo("temp"),
            drift_meV_atom=1000 * (l.get_thermo("etotal") - initial) / len(a),
        )
        try:
            result["topology"] = topology == infer_molecules(end)
        except ValueError:
            result["topology"] = False
        np.save(folder / "positions.npy", end.positions)
        write(folder / "results.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    with device(None if sys.argv[1] == "cpu" else 0):
        run(Path("runs") / sys.argv[2], sys.argv[1], int(sys.argv[3]))
