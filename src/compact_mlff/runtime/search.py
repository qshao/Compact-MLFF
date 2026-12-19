"""Optional, pre-validation native timing for automatic architecture selection."""

from pathlib import Path
import os
import tempfile
import numpy as np
from ..data.split import sha256
from ..auto.measure import profile
from .bridge import Native, export_model
from .qualification import compare, prediction


def library():
    path = os.environ.get("CMLFF_LIBRARY")
    if not path or not Path(path).is_file():
        raise ValueError("Set CMLFF_LIBRARY to an explicitly trusted native library")
    return Path(path).resolve()


def eligible(spec, elements):
    return (
        spec["family"] in ("radial", "angular", "message")
        and spec["width"] <= 32
        and spec["depth"] <= 2
        and spec["radial"] * elements <= 32
        and elements <= 4
    )


def native_measurement(c, model, frames, reference, device, full):
    lib = library()
    if sha256(lib) != c["runtime_sha256"]:
        raise ValueError("Native runtime changed")
    with tempfile.TemporaryDirectory() as temp:
        path = export_model(model, Path(temp) / "trial.cmlff")
        with Native(
            path, lib, backend=device, threads=c["auto"]["native_threads"]
        ) as calc:
            thresholds = (
                [1e-9, 1e-8, 1e-9]
                if model["precision"] == "float64"
                else [1e-5, 1e-4, 1e-5]
            )
            parity = compare(
                calc,
                frames,
                [prediction(reference, f.atoms) for f in frames],
                thresholds,
            )
            if not parity["passed"]:
                raise ValueError("Compiled candidate failed parity")
            samples = [
                profile(
                    calc,
                    frames[0].atoms,
                    "cpu",
                    c["auto"]["repeats"] if full else 3,
                    c["options"]["dt_fs"],
                    full,
                )
                for _ in range(3 if full else 1)
            ]
            result = {
                k: float(np.median([row[k] for row in samples])) for k in samples[0]
            }
            result["resident_gpu_bytes"] = calc.device_bytes()
            result.update(
                engine="native-" + device,
                parity=parity,
                blocks=samples,
                native_bytes=path.stat().st_size,
            )
            return result
