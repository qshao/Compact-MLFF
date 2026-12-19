"""Versioned export and Python bindings. No PyTorch required for inference."""

import ctypes as ct
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.data import chemical_symbols
from ase.formula import Formula
from ase.stress import full_3x3_to_voigt_6_stress

from ..study.storage import read, verify


def build(
    directory,
    cuda=False,
    architecture=None,
    compiler=None,
    lammps_include=None,
    lammps_library=None,
):
    dest = Path(directory).resolve()
    cmd = [
        "cmake",
        "-S",
        str(Path(__file__).parent / "native"),
        "-B",
        str(dest),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMLFF_CUDA=" + ("ON" if cuda else "OFF"),
    ]
    if bool(lammps_include) != bool(lammps_library):
        raise ValueError("Supply both LAMMPS include directory and shared library")
    cmd.append("-DCMLFF_LAMMPS=" + ("ON" if lammps_include else "OFF"))
    if lammps_include:
        cmd.extend(
            [
                "-DLAMMPS_INCLUDE_DIR=" + str(lammps_include.resolve(strict=True)),
                "-DLAMMPS_LIBRARY=" + str(lammps_library.resolve(strict=True)),
            ]
        )
    if architecture is not None:
        cmd.append("-DCMAKE_CUDA_ARCHITECTURES=" + str(architecture))
    if compiler:
        cmd.append("-DCMAKE_CUDA_COMPILER=" + str(compiler))
    subprocess.run(cmd, check=True)
    subprocess.run(["cmake", "--build", str(dest), "--parallel", "2"], check=True)
    return dest / "libcompactmlff.so"


def export_bundle(bundle, path):
    folder = Path(bundle)
    passport = verify(folder)
    meta = passport["model"]
    if meta["family"] != "auto" or passport["units"] != ["eV", "eV/angstrom"]:
        raise ValueError("Require a neural study bundle with eV and Angstrom units")
    return export_model(read(folder / meta["file"], meta["sha256"]), path, passport)


def export_model(model, path, provenance=None):
    p = model["prior"]
    s = model["spec"]
    b = p["basis"]
    species = b["species"]
    n = len(species)
    w, k, d = s["width"], s["radial"], s["depth"]
    if (
        s["family"] not in ("radial", "angular", "message")
        or p["charges"] is not None
        or b["embedded"]
        or any(p["state"].values())
        or not 1 <= n <= 4
        or not 1 <= w <= 32
        or not 2 <= k <= 32 // n
        or not 2 <= b["width"] <= 32
        or d not in (1, 2)
        or model["precision"] not in ("float32", "float64")
        or species != sorted(set(species))
        or not 0 < s["cutoff"] <= b["cutoff"]
        or not 0.75 <= b["cutoff"] < 100
    ):
        raise ValueError("Unsupported native model, state or basis")
    angular = ["radial", "angular", "message"].index(s["family"])
    dims = [
        int(p["periodic"]),
        n,
        b["width"],
        angular,
        w,
        d,
        k,
        int(s["repulsion"]),
        b["cutoff"],
        s["cutoff"],
    ]
    counts = Formula(p["composition"]).count()
    if set(counts) != {chemical_symbols[i] for i in species}:
        raise ValueError("Inconsistent composition")
    for i in species:
        dims.extend([i, counts[chemical_symbols[i]]])

    def pack(values, shape):
        x = np.asarray(values, dtype=np.float64)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Invalid parameter shape or value")
        return " ".join(map(str, x.ravel().tolist()))

    lines = [
        " ".join(map(str, dims)),
        pack(p["weights"], (1 + b["width"] * n * (n + 1) // 2,)),
    ]
    fields = {}
    for j in range(d):
        fields[f"body.{2 * j}.weight"] = (
            w,
            w if j else n * (1 + k * (1 + bool(angular))),
        )
        fields[f"body.{2 * j}.bias"] = (w,)
    if angular == 2:
        fields["update.0.weight"] = (w, 2 * w)
        fields["update.0.bias"] = (w,)
    fields["output.weight"] = (1, w)
    if set(model["weights"]) != set(fields):
        raise ValueError("Unexpected parameters")
    lines.extend(pack(model["weights"][name], shape) for name, shape in fields.items())
    meta = dict(
        source=provenance,
        application_validated=False,
        precision=model["precision"],
        spec=s,
        composition=p["composition"],
        units=["eV", "Angstrom"],
        periodic=p["periodic"],
    )
    lines.append("META " + json.dumps(meta, sort_keys=True, allow_nan=False))
    body = ("\n".join(lines) + "\n").encode()
    data = b"CMLFF1 " + hashlib.sha256(body).hexdigest().encode() + b"\n" + body
    with Path(path).open("xb") as f:
        f.write(data)
    return Path(path)


class Native(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, path, library, *, threads=1, backend="cpu", mode="double"):
        super().__init__()
        self.lib = lib = ct.CDLL(str(Path(library).resolve()))
        ptr = ct.c_void_p
        integer = ct.c_int
        lib.cmlff_error.restype = ct.c_char_p
        if lib.cmlff_version() != 1:
            raise ValueError("Wrong CMLFF ABI")
        lib.cmlff_load.argtypes = [ct.c_char_p, integer, integer, integer]
        lib.cmlff_load.restype = ptr
        lib.cmlff_free.argtypes = [ptr]
        lib.cmlff_free.restype = None
        lib.cmlff_device_bytes.argtypes = [ptr]
        lib.cmlff_device_bytes.restype = ct.c_ulonglong
        buf = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        lib.cmlff_compute.argtypes = [
            ptr,
            integer,
            np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
            buf,
            buf,
            integer,
            buf,
            buf,
            buf,
        ]
        self.handle = lib.cmlff_load(
            bytes(Path(path)),
            ["cpu", "cuda"].index(backend),
            ["double", "mixed", "int8"].index(mode),
            threads,
        )
        if not self.handle:
            raise ValueError(lib.cmlff_error().decode())

    def device_bytes(self):
        return self.lib.cmlff_device_bytes(self.handle)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.cmlff_free(self.handle)
            self.handle = None
            self.reset()

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def check_state(self, atoms, tol=1e-15):
        if (
            any(atoms.info.get(k, 0) != 0 for k in ("total_charge_e", "charge", "spin"))
            or abs(atoms.get_initial_charges().sum()) > 1e-8
            or atoms.get_initial_magnetic_moments().any()
        ):
            raise ValueError("Neutral closed shell required")
        return super().check_state(atoms, tol)

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        self.check_state(a)
        if a.pbc.any() != a.pbc.all():
            raise ValueError("Partial PBC unsupported")
        e, f, v = np.empty(1), np.empty((len(a), 3)), np.empty((3, 3))
        if self.lib.cmlff_compute(
            self.handle,
            len(a),
            np.ascontiguousarray(a.numbers, dtype=np.int32),
            np.ascontiguousarray(a.positions, dtype=float),
            np.ascontiguousarray(a.cell.array, dtype=float),
            int(a.pbc.all()),
            e,
            f,
            v,
        ):
            raise ValueError(self.lib.cmlff_error().decode())
        self.results = dict(energy=float(e[0]), forces=f)
        if a.pbc.all():
            self.results["stress"] = full_3x3_to_voigt_6_stress(-v / a.get_volume())
