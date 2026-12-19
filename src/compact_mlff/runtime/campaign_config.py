"""Validate monitoring, dynamics and acquisition policies before execution."""

from pathlib import Path

from ..auto.policy import settings
from ..physics.base import content_hash
from ..study.inputs import development_path
from ..study.schema import fields, number, read_config
from ..study.storage import read
from . import calibration, guard
from .resident import KERNELS


def config(file):
    raw = read_config(file)
    keys = ["study", "lmp", "plugin", "start", "radius", "spread_meV_A"]
    defaults = dict(
        guard=None,
        skin=0.5,
        resident=False,
        resident_kernel="classic",
        fixed_water=False,
        cumulative_drift_meV_atom=None,
        ensemble="NVE",
        graph=False,
        pressure_bar=1.0,
        precision="double",
        max_temperature_factor=4.0,
        max_volume_factor=1.5,
        segments=3,
        steps=50,
        dt_fs=0.25,
        temperature_K=300,
        seed=37123,
        drift_meV_atom=1.0,
        attempts=4,
        displacement_A=0.05,
        min_contact_A=0.5,
        epochs=5,
        max_labels=0,
        max_cost=0,
        replicas=[],
        blocks=3,
    )
    fields(raw, keys, [*defaults, "reference", "auto", "search", "calibration"])
    if ("auto" in raw) == ("search" in raw):
        raise ValueError("Specify one frozen auto directory or inline search policy")
    if "search" in raw and settings(raw["search"])["native_threads"]:
        raise ValueError("For native-timed search run study auto first")
    p = {**defaults, **raw}
    if (
        p["ensemble"] not in ("NVE", "NVT", "NPT")
        or (type(p["graph"]) != bool and p["graph"] != "auto")
        or p["precision"] not in ("double", "auto")
    ):
        raise ValueError("Invalid dynamics policy")
    if p["cumulative_drift_meV_atom"] is not None:
        number(p["cumulative_drift_meV_atom"], "cumulative_drift_meV_atom")
        if p["ensemble"] != "NVE":
            raise ValueError("Cumulative drift requires NVE")
    if p["resident_kernel"] not in (*KERNELS, "auto"):
        raise ValueError("Invalid resident kernel")
    if not p["resident"] and (
        p["resident_kernel"] != "classic"
        or p["graph"]
        or p["ensemble"] != "NVE"
        or p["precision"] != "double"
    ):
        raise ValueError("Request resident dynamics")
    if p["precision"] == "auto" and ("reference" in p or "calibration" in p):
        raise ValueError("Require double for reference or calibrated campaigns")
    from math import isfinite

    if type(p["pressure_bar"]) not in (float, int) or not isfinite(p["pressure_bar"]):
        raise ValueError("Invalid pressure")
    for key in ("max_temperature_factor", "max_volume_factor"):
        number(p[key], key)
        if p[key] <= 1:
            raise ValueError("Invalid stability margin")
    if p["skin"] not in (0.5, "auto", 0.3, 0.8):
        raise ValueError("Invalid neighbor skin")
    if p["guard"] is not None:
        p["guard"] = guard.settings(p["guard"])
        if p["precision"] != "double" or (
            p["guard"]["mode"] == "reactive" and p["fixed_water"]
        ):
            raise ValueError(
                "Physical guard needs double precision and a consistent topology policy"
            )
    if type(p["fixed_water"]) != bool:
        raise ValueError("Expected boolean fixed_water")
    if type(p["resident"]) is not bool:
        raise ValueError("resident must be boolean")
    for k in {"study", "auto", "lmp", "plugin"} & p.keys():
        p[k] = str((Path(file).resolve().parent / p[k]).resolve())
    for k in ["segments", "steps", "seed", "attempts", "epochs", "blocks"]:
        number(p[k], k, True)
    for k in [
        "radius",
        "spread_meV_A",
        "dt_fs",
        "temperature_K",
        "min_contact_A",
        "displacement_A",
        "drift_meV_atom",
    ]:
        number(p[k], k)
    if (
        not 0.01 <= p["displacement_A"] <= 0.5
        or p["min_contact_A"] < 0.35
        or p["seed"] >= 900000000
    ):
        raise ValueError("Invalid seed or displacement/contact limits")
    if p["ensemble"] == "NPT" and p["steps"] % 10:
        raise ValueError("NPT steps must be divisible by ten")
    if not isinstance(p["replicas"], list) or any(
        type(n) != int or not 1 <= n <= 8 for n in p["replicas"]
    ):
        raise ValueError("Invalid cubic replica counts")
    if "reference" in p:
        ref = p["reference"]
        if isinstance(ref, dict) and "provenance" in ref:
            fields(ref, ["engine", "cost", "provenance"])
            archive = read(
                development_path(Path(file).resolve().parent / ref["provenance"])
            )
            fields(archive, ["engine", "settings", "file_sha256"])
            if ref["engine"] != "qe" or archive["engine"] != "qe":
                raise ValueError("Require QE provenance")
            p["reference"] = dict(
                engine="qe", cost=ref["cost"], settings=archive["settings"]
            )
            p["archived_method"] = content_hash(archive)
        number(p["max_labels"], "max_labels", True)
        number(p["max_cost"], "max_cost")
    elif p["max_labels"] != 0 or p["max_cost"] != 0:
        raise ValueError("Require a reference for a nonzero budget")
    if "calibration" in p:
        calibration.configure(p, Path(file).resolve().parent)
    return p
