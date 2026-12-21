"""Optional full-list packer for the workstation LAMMPS build."""

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from compact_mlff.study.storage import sha256, write

from .plan import OUT

SOURCE = Path(__file__).with_name("neighbors.cpp")
INC = Path(os.getenv("MG_LAMMPS_SRC", "vendor/lammps/src"))
LIB = OUT.parents[1] / "p51/lmp"


def build():
    folder = OUT / "native" / sha256(SOURCE)
    folder.mkdir(parents=True, exist_ok=True)
    so = folder / "neighbors.so"
    if not so.exists():
        tmp = folder / f"tmp-{os.getpid()}.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{INC}",
                str(SOURCE),
                f"-L{LIB}",
                "-llammps",
                f"-Wl,-rpath,{LIB}",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(so)
    write(
        folder / "build.json",
        {
            "code": sha256(SOURCE),
            "header": sha256(INC / "library.h"),
            "library": sha256(LIB / "liblammps.so"),
            "binary": sha256(so),
        },
    )
    return so


class Packer:
    def __init__(self, lmp, a, capacity, path):
        if (
            not np.array_equal(a.cell.array, np.diag(a.cell.lengths()))
            or not a.pbc.all()
            or a.cell.lengths().min() <= 6.5
        ):
            raise ValueError("Expected fully periodic orthorhombic salt")
        self.n = len(a)
        self.lmp = lmp
        self.capacity = capacity
        self.lengths = np.ascontiguousarray(a.cell.lengths(), np.float64)
        self.lib = ctypes.CDLL(str(path))
        self.call = self.lib.mg_neighbors
        self.call.restype = ctypes.c_int

        def array(dtype, shape):
            return np.ctypeslib.ndpointer(
                dtype=dtype, shape=shape, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
            )

        self.call.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_int] * 3),
            array(np.float64, (3,)),
            array(np.int64, (capacity,)),
            array(np.int64, (capacity,)),
            array(np.float64, (capacity, 3)),
        ]
        self.buffers = (
            np.empty(capacity, np.int64),
            np.empty(capacity, np.int64),
            np.empty((capacity, 3), np.float64),
        )

    def edges(self, target):
        idx = self.lmp.find_pair_neighlist("zero")
        count = self.call(
            self.lmp.lmp, idx, self.n, self.capacity, self.lengths, *self.buffers
        )
        if count <= 0:
            raise ValueError(f"LAMMPS neighbor packing failed ({count})")
        return tuple(torch.as_tensor(b, device=target) for b in self.buffers)


if __name__ == "__main__":
    print(build())
