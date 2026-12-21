"""FP64 full LAMMPS NVE on tiled NaCl, with a common callback for both models."""

import copy
import gc
import sys
import time

import numpy as np
import torch
from accelerated import Engine
from ase.io.lammpsdata import write_lammps_data
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from lammps import lammps
from lammps_water import Force
from matched_md import MaceEngine
from torchpme.lib.kvectors import get_ns_mesh

from ion_fit import FOLDER, restore
from ion_model import graph
from salt_common import MPA, MPA_HASH, lease, others, read, sha256, write
from selection import frame, pool

REPS = {64: (1, 1, 1), 128: (2, 1, 1), 256: (2, 2, 1), 512: (2, 2, 2), 1024: (4, 2, 2)}


class FixedMesh(torch.nn.Module):
    """Fixed-cell, fully periodic PME interpolation with a precomputed filter."""

    def __init__(self, solver, cell):
        super().__init__()
        self.interp = solver.mesh_interpolator
        self.filt = solver.kspace_filter
        ns = get_ns_mesh(cell, solver.mesh_spacing)
        self.shape = tuple(ns.tolist())
        self.interp.update(cell, ns)
        self.filt.update(cell, ns)
        self.iv = cell.det().abs().reciprocal()
        self.selfterm = solver.potential.self_contribution()
        self.bg = solver.potential.background_correction()

    def forward(self, q, c, x, idx, dist):
        self.interp.compute_weights(x)
        # Fix the shape before capture, avoiding a synchronizing int(cuda_tensor).
        m = self.interp
        w = m.interpolation_weights
        basis = w[m.x_shifts, :, 0] * w[m.y_shifts, :, 1] * w[m.z_shifts, :, 2]
        grid = q.new_zeros((q.shape[1], *self.shape))
        for k in range(q.shape[1]):
            grid[k].index_put_(
                (m.x_indices, m.y_indices, m.z_indices),
                q[:, k] * basis,
                accumulate=True,
            )
        phi = self.interp.mesh_to_points(self.filt(grid)) * self.iv
        return (phi - q * self.selfterm - 2 * self.bg * q.sum(0) * self.iv) / 2


class IonEngine(Engine):
    def __init__(self, model, g):
        x, self.cell, self.z, edges, _ = g
        self.model = copy.deepcopy(model)
        for name in ("coulomb", "dispersion"):
            setattr(self.model, name, FixedMesh(getattr(self.model, name), self.cell))
        self.x = x.clone()
        self.edges = tuple(v.clone() for v in edges)
        self.replay = None

    def _force(self, x, edges):
        x = x.detach().requires_grad_()
        e = self.model(x, self.cell, self.z, *edges)
        f = -torch.autograd.grad(e, x)[0]
        i, j, s = edges
        return e.detach(), f, (x[j] - x[i] + s @ self.cell).norm(dim=1).amin().detach()


class Teacher:
    def __init__(self, a):
        from mace.calculators import MACECalculator

        if sha256(MPA) != MPA_HASH:
            raise ValueError("Wrong teacher")
        self.calc = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float64",
            enable_cueq=True,
        )
        self.net = self.calc.models[0].requires_grad_(False).eval()
        self.batch = self.calc._atoms_to_batch(a).to_dict()
        self.cutoff = float(self.calc.r_max)
        self.offset = 0.0

    def evaluate(self, batch):
        out = self.net(batch, training=False, compute_stress=False)
        return out["energy"].detach(), out["forces"].detach()


class Callback(Force):
    minimum = 1.4

    def build(self, edges):
        g = graph(self.atoms, cutoff=self.calc.cutoff, device=self.target)
        data = (*g[:3], edges, None)
        if isinstance(self.calc, Teacher):
            return MaceEngine(self.calc, data, "native")
        return IonEngine(self.calc, data)

    def reference(self, a):
        if isinstance(self.calc, Teacher):
            return self.calc.evaluate(self.calc.calc._atoms_to_batch(a).to_dict())
        e, f = self.calc.predict(graph(a, cutoff=self.calc.cutoff, device=self.target))
        return e - self.calc.offset * len(a), f

    def extra(self):
        return {}

    def __call__(self, caller, step, n, ids, x, f):
        try:
            if self.error:
                raise self.error
            if n != len(self.atoms) or not np.array_equal(ids, np.arange(1, n + 1)):
                raise ValueError("Changed atom order")
            pos = torch.as_tensor(x, device=self.target)
            if self.engine is None or self.lmp.extract_setting("neigh_ago") == 0:
                edges = self.edges(x, ids)
                self.rebuilds += 1
                if self.engine is None:
                    self.atoms.positions[:] = x
                    self.engine = self.build(edges)
                    self.engine.capture()
                else:
                    self.engine.update_edges(edges)
            e, forces, r = self.engine.step(pos)
            self.last = (
                torch.cat((e.view(1), r.view(1), forces.flatten())).cpu().numpy()
            )
            if not np.isfinite(self.last).all() or self.last[1] < self.minimum:
                raise ValueError("Unsafe contact or nonfinite prediction")
            self.closest = min(self.closest, float(self.last[1]))
            f[:] = self.last[2:].reshape(n, 3)
            self.lmp.fix_external_set_energy_global("network", float(self.last[0]))
            self.calls += 1
        except Exception as exc:  # noqa: BLE001 - propagate after the native callback returns
            self.error = exc
            f.fill(0)
            self.lmp.force_timeout()

    def check(self):
        if self.error:
            raise self.error
        a = self.atoms.copy()
        a.positions[:] = self.lmp.numpy.extract_atom("x")[: len(a)]
        e, f = self.reference(a)
        delta = [
            abs(float(e) - self.last[0]),
            float(np.max(np.abs(f.cpu().numpy().ravel() - self.last[2:]))),
            abs(self.lmp.get_thermo("pe") - self.last[0]),
        ]
        if not all(x < 1e-7 for x in delta):
            raise ValueError(delta)
        self.checks.append(delta)


def measure(folder, a, calc, steps=2000, dt=1.0, temperature=1150, callback=Callback):
    a = a.copy()
    a.wrap()
    MaxwellBoltzmannDistribution(
        a, temperature_K=temperature, rng=np.random.default_rng(808)
    )
    Stationary(a)
    folder.mkdir(parents=True)
    with (folder / "input.data").open("w") as fp:
        write_lammps_data(fp, a, masses=True, velocities=True)
    lmp = lammps(cmdargs=["-log", str(folder / "log.lammps"), "-screen", "none"])
    try:
        lmp.commands_string(f"""units metal
atom_style atomic
atom_modify sort 0 0.0
read_data {folder}/input.data
pair_style zero {calc.cutoff} full
pair_coeff * *
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
fix network all external pf/callback 1 1
fix_modify network energy yes
fix integrate all nve
timestep {dt * 0.001}
thermo_style custom step temp pe ke etotal
thermo 100
""")
        cb = callback(lmp, calc, a, "cuda", "graph")
        cb.closest = np.inf
        lmp.set_fix_external_callback("network", cb)
        lmp.command("run 0")
        cb.check()
        lmp.command("run 10 pre no post no")
        cb.check()
        start = lmp.get_thermo("etotal")
        n = cb.calls
        count = cb.rebuilds
        torch.cuda.synchronize()
        times = []
        temp = []
        drift = []
        positions = []
        for k in range(0, steps, 100):
            before = time.perf_counter()
            lmp.command(f"run {min(100, steps - k)} pre no post no")
            torch.cuda.synchronize()
            times.append(time.perf_counter() - before)
            if cb.error:
                raise cb.error
            drift.append(1000 * (lmp.get_thermo("etotal") - start) / len(a))
            temp.append(lmp.get_thermo("temp"))
            positions.append(lmp.numpy.extract_atom("x")[: len(a)].copy())
        cb.check()
        if cb.calls - n != steps or not np.isfinite(drift + temp).all():
            raise ValueError("Invalid duration")
        np.savez_compressed(
            folder / "positions.npz",
            positions=positions,
            numbers=a.numbers,
            cell=a.cell.array,
        )
        return {
            **cb.extra(),
            "steps": steps,
            "dt_fs": dt,
            "checks": cb.checks,
            "min_A": cb.closest,
            "delta_meV_atom": drift,
            "temp": temp,
            "block_seconds": times,
            "ms_step": 1000 * sum(times) / steps,
            "ns_day": 0.0864 * steps * dt / sum(times),
            "rebuilds": cb.rebuilds - count,
            "input_hash": sha256(folder / "input.data"),
            "positions": sha256(folder / "positions.npz"),
        }
    finally:
        lmp.close()


def run(gpu, sizes, baseline=False):
    if baseline:
        selected = "mpa"
    else:
        selected = read(FOLDER / "selection.json")["selected"]
        rec = read(FOLDER / f"{selected}.json")
        valid = read(FOLDER / "validation.json")[selected]
        if not passes(valid):
            raise ValueError("Accuracy gate failed")
    initial = frame(pool(7404)["7404-15000"])
    for size in sizes:
        a = initial.repeat(REPS[size])
        for arm in dict.fromkeys((selected, "mpa")):
            folder = FOLDER / "lammps" / str(size) / arm
            if (folder / "result.json").exists():
                saved = read(folder / "result.json")
                if (
                    saved.get("checkpoint")
                    != (MPA_HASH if arm == "mpa" else sha256(FOLDER / f"{arm}.json"))
                    or saved.get("gpu") != gpu
                    or saved["positions"] != sha256(folder / "positions.npz")
                    or max(map(abs, saved["delta_meV_atom"])) > 2
                ):
                    raise ValueError("Invalid archived trajectory")
                continue
            if others(gpu):
                raise SystemExit(75)
            if folder.exists():
                folder.rename(folder.with_name(f"{arm}-interrupted-{time.time_ns()}"))
            gc.collect()
            torch.cuda.empty_cache()
            calc = Teacher(a) if arm == "mpa" else restore(rec).cuda()
            result = measure(folder, a, calc)
            result.update(
                checkpoint=MPA_HASH if arm == "mpa" else sha256(FOLDER / f"{arm}.json"),
                gpu=gpu,
                script=sha256(__file__),
                torch=str(torch.__version__),
            )
            write(folder / "result.json", result)
            print(size, arm, result["ms_step"], flush=True)
            if max(map(abs, result["delta_meV_atom"])) > 2:
                raise ValueError("NVE gate failed")
            del calc
        if (
            read(folder / "result.json")["input_hash"]
            != read(folder.parent / selected / "result.json")["input_hash"]
        ):
            raise ValueError("Changed start")


def passes(val):
    return (
        val["energy_meV_atom"] <= 5
        and val["all"]["rmse"] <= 0.1
        and val["all"]["p95"] <= 0.35
        and val["all"]["max"] <= 0.8
    )


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    with lease(gpu), torch.cuda.stream(torch.cuda.Stream()):
        baseline = sys.argv[2] == "--teacher"
        run(gpu, list(map(int, sys.argv[3:] if baseline else sys.argv[2:])), baseline)
