"""Checked LAMMPS segments and repeatable strong/size scaling measurements."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from ase.io import read as atoms_read
from ase.io import write as atoms_write

from ..data.split import sha256
from ..physics.cache import structure_hash
from ..study.schema import number
from ..study.storage import inventory, read, write
from .bridge import Native
from .resident import KERNELS


class ParityError(ValueError):
    """Numerical disagreement with the independent FP64 reference."""


def tools(exe, plugin):
    lib = plugin.with_name("libcompactmlff.so")
    if not re.fullmatch(r"[A-Za-z0-9_./+-]+", str(plugin)):
        raise ValueError("Use a plugin path without LAMMPS metacharacters")
    if not os.access(exe, os.X_OK):
        raise ValueError("Executable LAMMPS required")
    return {p.name: sha256(p) for p in (exe, plugin, lib)}


def segment(
    folder,
    exe,
    plugin,
    model,
    atoms,
    *,
    gpu,
    steps,
    dt,
    seed,
    temperature,
    previous=None,
    blocks=1,
    warmup=0,
    mpi=None,
    ranks=1,
    resident=False,
    ensemble="NVE",
    pressure_bar=1.0,
    graph=False,
    mixed=False,
    skin=0.5,
    resident_kernel="classic",
):
    """One checked segment. Store complete restart state. Compare the first step to CPU."""
    for val in (steps, blocks, ranks, seed):
        number(val, "integer execution parameter", True)
    if type(warmup) != int or warmup < 0:
        raise ValueError("Invalid warmup")
    number(dt, "dt")
    number(temperature, "temperature")
    folder = Path(folder)
    symbols = sorted(set(atoms.get_chemical_symbols()))
    if (
        not atoms.pbc.all()
        or np.any(np.triu(atoms.cell.array, 1) != 0)
        or np.any(atoms.cell.array.diagonal() <= 0)
    ):
        raise ValueError("Require a periodic restricted LAMMPS cell")
    if gpu is not None and ranks != 1:
        raise ValueError(
            "Use an external rank-specific GPU launcher for distributed CUDA"
        )
    if resident and (gpu is None or ranks != 1 or max(steps, warmup) > 100000):
        raise ValueError(
            "Resident integration requires one CUDA rank, restricted cell and bounded blocks"
        )
    if (
        ensemble not in ("NVE", "NVT", "NPT")
        or any(type(v) != bool for v in (graph, mixed, resident))
        or (not resident and (ensemble != "NVE" or graph or mixed))
    ):
        raise ValueError("Invalid resident dynamics")
    if (
        type(pressure_bar) not in (float, int)
        or not np.isfinite(pressure_bar)
        or (ensemble == "NPT" and (steps % 10 or warmup % 10))
    ):
        raise ValueError("Invalid pressure or NPT interval")
    key = dict(
        ensemble=ensemble,
        pressure_bar=pressure_bar,
        graph=graph,
        mixed=mixed,
        resident=resident,
        binary=tools(exe, plugin),
        model=sha256(model),
        structure=structure_hash(atoms),
        gpu=gpu,
        steps=steps,
        dt=dt,
        seed=seed,
        temperature=temperature,
        blocks=blocks,
        warmup=warmup,
        ranks=ranks,
        previous=sha256(previous) if previous else None,
    )
    if type(skin) not in (int, float) or skin not in (0.3, 0.5, 0.8):
        raise ValueError("Invalid neighbor skin")
    if resident_kernel not in KERNELS or (
        not resident and resident_kernel != "classic"
    ):
        raise ValueError("Invalid resident kernel")
    if resident_kernel != "classic":
        key["resident_kernel"] = resident_kernel
    if skin != 0.5:
        key["skin"] = skin
    done = folder / "segment.json"
    if done.exists():
        item = read(done)
        files = inventory(folder)
        files.pop("segment.json")
        if item["key"] != key or files != item["files"]:
            raise ValueError("Changed LAMMPS segment")
        return item
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, folder / "model.cmlff")
    if previous:
        shutil.copyfile(previous, folder / "previous.bin")
        load = "read_restart previous.bin"
    else:
        atoms_write(
            folder / "atoms.data",
            atoms,
            format="lammps-data",
            masses=True,
            specorder=symbols,
        )
        load = "read_data atoms.data"
    cmd = [str(exe), "-in", "run.in", "-log", "none"]
    if ranks != 1:
        cmd = [str(mpi), "-n", str(ranks), *cmd]
    init = "" if previous else f"velocity all create {temperature} {seed} mom yes"
    dynamics = f"fix integrate all nve\nrun {warmup}\n" + f"run {steps}\n" * blocks
    if resident:
        extra = (
            f" {KERNELS.index(resident_kernel)} {skin}"
            if resident_kernel != "classic" or skin != 0.5
            else ""
        )
        counts = ([warmup] if warmup else []) + [steps] * blocks
        dynamics = "run 0\n" + "".join(
            f"compact_md {count} {0 if ensemble == 'NVE' else temperature} {int(ensemble == 'NPT')} {pressure_bar} {(seed - 1 + j) % 899999999 + 1} {int(graph)}{extra}\nrun 0\n"
            for j, count in enumerate(counts)
        )
    script = (
        f"""plugin load {plugin}
units metal
atom_style atomic
{load}
pair_style compactmlff {"cpu" if gpu is None else "cuda"}{" mixed" if mixed else ""}
pair_coeff * * model.cmlff {" ".join(symbols)}
neighbor {skin} bin
neigh_modify every 1 delay 0 check yes
timestep {dt * 0.001}
thermo {steps}
thermo_style custom step pe etotal pxx pyy pzz pxy pxz pyz temp vol
thermo_modify format float %.17g
run 0
write_dump all custom initial.dump id type x y z fx fy fz modify sort id format float %.17g
{init}
"""
        + dynamics
        + """write_dump all custom end.dump id type x y z vx vy vz modify sort id format float %.17g
write_restart restart.bin
"""
    )
    (folder / "run.in").write_text(script)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with (folder / "run.log").open("w") as out:
        subprocess.run(
            cmd, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT, check=True
        )
    text = (folder / "run.log").read_text()
    rows = np.asarray(
        [
            list(map(float, line.split()))
            for line in text.splitlines()
            if len(line.split()) == 11 and line.split()[0].isdigit()
        ]
    )
    rates = list(map(float, re.findall(r"([\d.eE+-]+) timesteps/s", text)))[-blocks:]
    if resident:
        rates = list(
            map(
                float,
                re.findall(
                    r"Compact resident (?:NVE|NVT|NPT) ([0-9.eE+-]+) timesteps/s", text
                ),
            )
        )[-blocks:]
    if (
        len(rates) != blocks
        or not np.isfinite(rates).all()
        or min(rates) <= 0
        or len(rows) < 3
        or not np.isfinite(rows).all()
        or rows[-1, 0] - rows[0, 0] != steps * blocks + warmup
        or "Total wall time" not in text
    ):
        raise ValueError("Incomplete dynamics")
    initial = atoms_read(
        folder / "initial.dump", format="lammps-dump-text", specorder=symbols
    )
    actual = initial.get_forces()
    with Native(model, plugin.with_name("libcompactmlff.so")) as calc:
        initial.calc = calc
        diff = float(abs(initial.get_forces() - actual).max())
        de = float(abs(initial.get_potential_energy() - rows[0, 1]) / len(atoms))
        dp = (
            None
            if previous
            else float(
                abs(
                    -initial.get_stress()[[0, 1, 2, 5, 4, 3]] * 1.6021765e6
                    - rows[0, 3:9]
                ).max()
            )
        )
    if (
        not np.isfinite([diff, de, dp or 0.0]).all()
        or diff > (1e-4 if mixed else 1e-7)
        or de > (1e-5 if mixed else 1e-8)
        or (dp is not None and dp > (1.0 if mixed else 1e-4))
    ):
        raise ParityError(f"LAMMPS parity failed {de} {diff} {dp}")
    result = dict(
        key=key,
        files=inventory(folder),
        force_error=diff,
        energy_error=de,
        pressure_error_bar=dp,
        steps_per_second=rates,
        median=float(np.median(rates)),
        atoms=len(atoms),
        temperature_K=float(rows[-1, 9]),
        volume_A3=float(rows[-1, 10]),
        initial_eV_atom=float(rows[1, 2] / len(atoms)),
        final_eV_atom=float(rows[-1, 2] / len(atoms)),
        pressure_bar=float(rows[-1, 3:6].mean()),
        drift_meV_atom=None
        if ensemble != "NVE"
        else float(1000 * abs(rows[-1, 2] - rows[1, 2]) / len(atoms)),
    )
    write(done, result)
    return result


def endpoint(folder, atoms):
    return atoms_read(
        folder / "end.dump",
        format="lammps-dump-text",
        specorder=sorted(set(atoms.get_chemical_symbols())),
    )


def select_precision(out, exe, plugin, model, atoms, args):
    """Keep FP64 unless a matched 30 step NVE probe passes and wins on time."""
    results = {}
    probes = dict(
        args,
        steps=10,
        ensemble="NVE",
        blocks=3,
        warmup=0,
        temperature=args["temperature"],
    )
    for mode in ("double", "mixed"):
        folder = out / f"probe-{mode}"
        try:
            results[mode] = segment(
                folder, exe, plugin, model, atoms, **probes, mixed=mode == "mixed"
            )
        except ParityError as exc:
            if mode == "double":
                raise
            write(out / "precision.json", dict(selected="double", rejected=str(exc)))
            return False
    a, b = [endpoint(out / f"probe-{mode}", atoms) for mode in results]
    from ase.geometry import find_mic

    distance = float(find_mic(a.positions - b.positions, a.cell, pbc=True)[1].max())
    delta = float(np.max(abs(a.get_velocities() - b.get_velocities())))
    drift = abs(
        results["double"]["drift_meV_atom"] - results["mixed"]["drift_meV_atom"]
    )
    rates = {k: v["median"] for k, v in results.items()}
    use = (
        distance < 1e-5
        and delta < 1e-4
        and drift < 0.01
        and rates["mixed"] > 1.05 * rates["double"]
    )
    write(
        out / "precision.json",
        dict(
            rates=rates,
            position_A=distance,
            velocity_A_ASE=delta,
            drift_delta=drift,
            selected="mixed" if use else "double",
        ),
    )
    return use


def tune_graph(out, exe, plugin, model, atoms, args):
    """Choose capture on this device only after matched endpoint checks."""
    from ase.geometry import find_mic

    options = []
    for capture in [False, True]:
        folder = out / f"capture-{int(capture)}"
        probe = dict(args, graph=capture, ensemble="NVE", steps=20, warmup=10, blocks=3)
        row = segment(folder, exe, plugin, model, atoms, **probe)
        options.append((row, endpoint(folder, atoms)))
    (direct, x), (graph, y) = options
    delta = float(find_mic(x.positions - y.positions, x.cell, pbc=True)[1].max())
    dv = float(np.max(abs(x.get_velocities() - y.get_velocities())))
    use = delta < 1e-7 and dv < 1e-6 and graph["median"] > direct["median"] * 1.03
    write(
        out / "tuning.json",
        dict(
            position_A=delta,
            velocity_delta=dv,
            graph=use,
            direct_rates=direct["steps_per_second"],
            graph_rates=graph["steps_per_second"],
        ),
    )
    return use


def choose_skin(rows):
    baseline = rows[0]
    eligible = [
        r
        for r in rows[1:]
        if r["position_A"] < 1e-7
        and r["velocity_delta"] < 1e-6
        and r["median"] > baseline["median"] * 1.03
    ]
    return max(eligible, key=lambda row: row["median"], default=baseline)["skin"]


def tune_skin(out, exe, plugin, model, atoms, args):
    """Compare skins on matched NVE probes. Resident boxes may not fit 0.8 Å."""
    from ase.geometry import find_mic

    rows = []
    skins = (0.5, 0.3) if args.get("resident") else (0.5, 0.3, 0.8)
    for skin in skins:
        folder = out / f"skin-{skin}"
        probe = dict(args, ensemble="NVE", skin=skin, steps=20, blocks=3, warmup=10)
        row = segment(folder, exe, plugin, model, atoms, **probe)
        x = endpoint(folder, atoms)
        if not rows:
            ref = x
        rows.append(
            dict(
                skin=skin,
                median=row["median"],
                rates=row["steps_per_second"],
                position_A=float(
                    find_mic(x.positions - ref.positions, x.cell, pbc=True)[1].max()
                ),
                velocity_delta=float(
                    np.max(abs(x.get_velocities() - ref.get_velocities()))
                ),
            )
        )
    selected = choose_skin(rows)
    write(out / "skin.json", dict(selected=selected, rows=rows))
    return selected
