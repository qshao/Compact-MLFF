"""Optional one-device regression of resident half lists through the public C ABI."""

import ctypes as ct
import os

import numpy as np
import pytest
from test_runtime import model, sample

from compact_mlff.runtime import Native, export_model
from compact_mlff.study.bundle import device


@pytest.fixture(scope="module")
def cuda_library():
    path = os.getenv("CMLFF_TEST_CUDA_LIBRARY")
    if not path:
        pytest.skip(
            "Set CMLFF_TEST_CUDA_LIBRARY and CUDA_VISIBLE_DEVICES for native GPU checks"
        )
    index = os.environ.get("CUDA_VISIBLE_DEVICES")
    if index not in ("0", "1"):
        pytest.fail("Select one physical GPU index")
    with device(int(index)):
        yield path


def advance(calc, atoms, kernel, graph, steps=9):
    run = calc.lib.cmlff_md_ex
    buf = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer, real = ct.c_int, ct.c_double
    run.argtypes = [
        ct.c_void_p,
        integer,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        buf,
        buf,
        buf,
        buf,
        real,
        real,
        integer,
        real,
        integer,
        real,
        integer,
        integer,
        integer,
        real,
    ]
    run.restype = integer
    h = atoms.cell.array
    box = np.array([*h.diagonal(), h[1, 0], h[2, 0], h[2, 1]])
    x = atoms.positions.copy()
    v = np.zeros_like(x)
    v[0, 0] = 42.0
    code = run(
        calc.handle,
        len(atoms),
        atoms.numbers.astype(np.int32),
        x,
        v,
        atoms.get_masses(),
        box,
        0.00025,
        9648.53,
        steps,
        0.0,
        0,
        0.0,
        1,
        int(graph),
        kernel,
        0.3,
    )
    if code:
        np.testing.assert_array_equal(x, atoms.positions)
        raise ValueError(calc.lib.cmlff_error().decode())
    return x, v


@pytest.mark.parametrize("family", ["radial", "angular", "message"])
def test_half_list(cuda_library, tmp_path, family):
    path = tmp_path / "model.cmlff"
    export_model(model(family), path)
    with Native(path, cuda_library, backend="cuda") as calc:
        a = sample()
        a.positions[1] = [0.6, 0, 0]
        a.positions[2] = [9.2, 0.5, 0]
        for atoms in (a, a.repeat((3, 2, 1)), a):
            # Include periodic contacts, the repulsive core and graph tails.
            ref = advance(calc, atoms, 1, False, 23)
            for capture in (False, True):
                actual = advance(calc, atoms, 4, capture, 23)
                for x, y in zip(actual, ref, strict=True):
                    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)
        a.positions[1] = a.positions[0]
        with pytest.raises(ValueError, match="Unsafe CUDA trajectory"):
            advance(calc, a, 4, True)


def test_overflow(cuda_library, tmp_path):
    path = tmp_path / "model.cmlff"
    export_model(model(), path)
    a = sample().repeat((90, 1, 1))
    a.set_cell(np.eye(3) * 12.0)
    # 270 distinct sites within the 4.3 A list radius, more than 256 per row.
    a.positions[:] = np.indices((7, 7, 7)).reshape(3, -1).T[: len(a)] * 0.4
    with Native(path, cuda_library, backend="cuda") as calc:
        with pytest.raises(ValueError, match="neighbor overflow"):
            advance(calc, a, 4, False, 1)
