"""Replay twenty actual Verlet lists per size against the Python callback."""

import sys
import time

import numpy as np
from lammps import lammps

from compact_mlff.study.storage import sha256, write

from . import cells, engine, neighbor_adapter
from .plan import OUT


def compare(path, a, so):
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        lmp.commands_string(f"""units metal
atom_style atomic
atom_modify sort 0 0.0
read_restart {path}
pair_style zero 5.8 full
pair_coeff * *
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
run 0
""")
        old = engine.Matched(lmp, None, a, "cpu", "graph")
        xyz = lmp.numpy.extract_atom("x")[: len(a)]
        ids = lmp.numpy.extract_atom("id")[: len(a)]
        start = time.perf_counter()
        expected = old.edges(xyz, ids)
        python_ms = 1000 * (time.perf_counter() - start)
        packer = neighbor_adapter.Packer(lmp, a, old.capacity, so)
        start = time.perf_counter()
        packed = packer.edges("cpu")
        native_ms = 1000 * (time.perf_counter() - start)
        for ref, v in zip(expected, packed, strict=True):
            np.testing.assert_array_equal(ref.numpy(), v.numpy())
        try:
            neighbor_adapter.Packer(lmp, a, 1, so).edges("cpu")
        except ValueError as exc:
            if "(-7)" not in str(exc):
                raise
        else:
            raise ValueError("Capacity guard failed")
        return {
            "snapshot": sha256(path),
            "capacity": old.capacity,
            "python_ms": python_ms,
            "native_ms": native_ms,
        }
    finally:
        lmp.close()


if __name__ == "__main__":
    tag = sys.argv[1]
    so = neighbor_adapter.build()
    root = OUT / "native" / tag
    write(
        root / "identity.json",
        {
            "source": sha256(__file__),
            "adapter": sha256(neighbor_adapter.__file__),
            "binary": sha256(so),
            "cpp": sha256(neighbor_adapter.SOURCE),
        },
    )
    for size in list(cells.REPEATS)[1:]:
        folder = OUT / "scaling" / tag / "2000steps/hybrid" / str(size)
        a = cells.initial(size)
        checks = [
            compare(folder / f"restart-{n}", a, so) for n in range(100, 2001, 100)
        ]
        write(root / f"{size}.json", checks)
        print(
            size,
            [np.median([row[k] for row in checks]) for k in ("python_ms", "native_ms")],
        )
