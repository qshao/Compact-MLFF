"""Measure FP32 MACE to separate model speed from precision policy."""

import gc
import sys
import time

import numpy as np
import torch
from lammps import lammps
from salt_common import MPA, MPA_HASH, lease, others
from salt_md import Teacher

from compact_mlff.study.storage import read, sha256, write

from . import cells, engine, scale
from .plan import END, OUT


class Single(Teacher):
    def __init__(self, a):
        from mace.calculators import MACECalculator

        if sha256(MPA) != MPA_HASH:
            raise ValueError("Changed pretrained weights")
        self.calc = MACECalculator(
            model_paths=str(MPA),
            device="cuda",
            default_dtype="float32",
            enable_cueq=True,
        )
        self.net = self.calc.models[0].requires_grad_(False).eval()
        self.batch = self.calc._atoms_to_batch(a).to_dict()
        self.cutoff = float(self.calc.r_max)
        self.offset = 0.0
        # MaceEngine stages callback inputs in the dtype of this buffer.
        self.batch["positions"] = self.batch["positions"].double()

    def evaluate(self, batch):
        data = dict(batch)
        for key in ("positions", "shifts", "unit_shifts"):
            data[key] = data[key].float()
        e, f = super().evaluate(data)
        return e.double(), f.double()


class Diagnostic(engine.Matched):
    def check(self):
        if self.error:
            raise self.error
        a = self.atoms.copy()
        a.positions[:] = self.lmp.numpy.extract_atom("x")[: len(a)]

        def delta(t):
            e, f = t.evaluate(t.calc._atoms_to_batch(a).to_dict())
            return [
                float(abs(float(e) - self.last[0]) / len(a)),
                float(
                    np.linalg.norm(
                        f.cpu().numpy() - self.last[2:].reshape(-1, 3), axis=1
                    ).max()
                ),
            ]

        single = delta(self.calc)
        high = delta(self.high)
        if not (
            single[0] <= 1e-4
            and single[1] <= 1e-4
            and abs(self.lmp.get_thermo("pe") - self.last[0]) <= 1e-7
        ):
            raise ValueError(("Padded graph mismatch", single))
        self.checks.append(
            {
                "single": single,
                "double": high,
                "numerical_pass": high[0] < 1e-7 and high[1] < 1e-5,
            }
        )


def measure(folder, a, gpu, source):
    record = folder / "state.json"
    state = read(record) if record.exists() else None
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        high = Teacher(a)
        calc = Single(a)
        if state:
            restart = folder / state["restart"]
            if sha256(restart) != state["sha"]:
                raise ValueError("Changed checkpoint")
            command = f"read_restart {restart}"
        else:
            command = f"read_data {source}"
        lmp.commands_string(f"""units metal
atom_style atomic
atom_modify sort 0 0.0
{command}
pair_style zero {calc.cutoff} full
pair_coeff * *
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
fix network all external pf/callback 1 1
fix_modify network energy yes
fix integrate all nve
timestep 0.001
thermo_style custom step temp pe ke etotal
thermo_modify format float %.17g
thermo 1
""")
        cb = Diagnostic(lmp, calc, a, "cuda", "graph")
        cb.closest = np.inf
        cb.high = high
        lmp.set_fix_external_callback("network", cb)
        lmp.command("run 0")
        cb.check()
        blocks = state["blocks"] if state else []
        start = state["start"] if state else float(lmp.get_thermo("etotal"))
        if int(lmp.get_thermo("step")) != 100 * len(blocks):
            raise ValueError("Invalid restart")
        for b in range(len(blocks), 20):
            if others(gpu) or time.time() > END - 100:
                raise SystemExit(75)
            end = (b + 1) * 100
            log = folder / f"thermo-{end}.log"
            lmp.command(f"log {log}")
            calls = cb.calls
            count = cb.rebuilds
            torch.cuda.synchronize()
            t = time.perf_counter()
            lmp.command("run 100 pre no post no")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            lmp.command("log none")
            if cb.error:
                raise cb.error
            if cb.calls - calls != 100:
                raise ValueError("Call count")
            v = scale.trace(log, end - 100, end)
            peak = 1000 * float(abs(v[:, -1] - start).max()) / len(a)
            blocks.append(
                {
                    "seconds": elapsed,
                    "end": end,
                    "peak": peak,
                    "min_A": float(cb.closest),
                    "thermo": sha256(log),
                    "rebuilds": cb.rebuilds - count,
                }
            )
            restart = folder / f"restart-{end}"
            lmp.command(f"write_restart {restart}")
            write(
                record,
                {
                    "start": start,
                    "blocks": blocks,
                    "restart": restart.name,
                    "sha": sha256(restart),
                },
                replace=True,
            )
            if peak > 2 or cb.closest < 1.4:
                break
        cb.check()
        peak = max(b["peak"] for b in blocks)
        closest = min(b["min_A"] for b in blocks)
        return {
            "steps": len(blocks) * 100,
            "ms_step": 10 * float(np.mean([r["seconds"] for r in blocks])),
            "min_A": closest,
            "peak_meV_atom": peak,
            "stable": len(blocks) == 20 and peak <= 2 and closest >= 1.4,
            "numerical_pass": all(r["numerical_pass"] for r in cb.checks),
            "checks": cb.checks,
            "blocks": blocks,
            "identity": read(folder / "identity.json"),
        }
    finally:
        lmp.close()


def run(gpu, tag):
    base = OUT / "scaling" / tag / "2000steps"
    with lease(gpu):
        for n in list(cells.REPEATS)[1:]:
            folder = base / "mpa32" / str(n)
            ref = read(base / "mpa" / str(n) / "identity.json")
            source = base / "mpa" / str(n) / "input.data"
            if (
                ref["gpu"] != gpu
                or ref["input"] != sha256(source)
                or ref["model"] != MPA_HASH
                or ref["torch"] != str(torch.__version__)
                or ref["name"] != torch.cuda.get_device_name()
            ):
                raise ValueError("Unmatched timing")
            write(
                folder / "identity.json",
                {
                    **ref,
                    "arm": "mpa32",
                    "code": sha256(__file__),
                    "precision": "float32",
                },
            )
            if (folder / "result.json").exists():
                continue
            result = measure(folder, cells.initial(n), gpu, source)
            write(folder / "result.json", result)
            print(n, result["ms_step"], result["stable"], result["checks"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
