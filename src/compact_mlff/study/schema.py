"""Study policy parsing and validation without file or calculator setup."""

import re
from pathlib import Path

import numpy as np
import yaml


def number(value, name, integer=False):
    if (
        type(value) not in (int, float)
        or (integer and type(value) != int)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"Expected positive {'integer' if integer else 'number'} for {name}")
    return value


def fields(obj, required, optional=()):
    if (
        not isinstance(obj, dict)
        or set(obj) - set(required) - set(optional)
        or set(required) - set(obj)
    ):
        raise ValueError(f"Expected fields {required}, optional {optional}. Received {obj}")


def name_ok(name):
    if not isinstance(name, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,62}", name):
        raise ValueError(f"Use a short identifier starting with a letter: {name}")


def validate(cfg):
    fields(
        cfg,
        [
            "scope",
            "systems",
            "methods",
            "target",
            "models",
            "accuracy",
            "budget",
            "cutoff",
            "radius",
            "seed",
        ],
        ["sampling", "generation", "chemistry", "search", "fidelity", "convergence", "plugins"],
    )
    if cfg["scope"] not in ("development", "SYNTHETIC_TEST_ONLY"):
        raise ValueError("Unsupported scope")
    for key in ("methods", "systems", "models"):
        if not isinstance(cfg[key], dict) or not cfg[key]:
            raise ValueError(f"Empty {key}")
        for name in cfg[key]:
            name_ok(name)
    if cfg["target"] not in cfg["methods"]:
        raise ValueError("Unknown target method")
    chem = cfg.get("chemistry", {})
    fields(chem, [], ["charge", "spin", "variable_composition"])
    if type(chem.get("variable_composition", False)) != bool:
        raise ValueError("variable_composition must be boolean")
    state = {k: chem.get(k, 0) for k in ("charge", "spin")}
    if any(state.values()) and ("generation" in cfg or "sampling" in cfg):
        raise ValueError("Use explicit pool structures for nonneutral/open-shell states")
    if chem.get("variable_composition") and any(
        m.get("family") != "network" for m in cfg["models"].values()
    ):
        raise ValueError("Variable composition requires network models")
    for system in cfg["systems"].values():
        fields(system, ["pool", "valid", "weight"])
        number(system["weight"], "weight")
    for method in cfg["methods"].values():
        fields(method, ["engine", "cost"], ["settings", "id", "size_exponent"])
        number(method["cost"], "relative cost")
        if not 0 < number(method.get("size_exponent", 1), "size exponent") <= 4:
            raise ValueError("Expected size exponent up to 4")
        engine = method["engine"]
        if engine not in ("stored", "morse", "qe", "xtb", "pyscf"):
            raise ValueError("Expected stored, morse, qe, xtb or pyscf")
        if (engine == "morse") != (cfg["scope"] == "SYNTHETIC_TEST_ONLY"):
            raise ValueError("Synthetic and scientific methods cannot be mixed")
        if engine == "stored":
            if (
                not isinstance(method.get("id"), str)
                or not method["id"].strip()
                or len(cfg["methods"]) != 1
            ):
                raise ValueError("Use one named reference method for a prelabelled dataset")
        elif not isinstance(method.get("settings"), dict):
            raise ValueError("Method settings required")
        if engine in ("pyscf", "xtb") and (
            any(method["settings"].get(k) != v for k, v in state.items())
        ):
            raise ValueError("Electronic method must match declared state")
    if "sampling" in cfg:
        sm = cfg["sampling"]
        fields(sm, ["temperature_K", "dt_fs", "stride", "frames", "max_displacement_A"])
        fields(sm["temperature_K"], cfg["systems"])
        for temperature in sm["temperature_K"].values():
            number(temperature, "temperature_K")
        for k in ("dt_fs", "stride", "frames", "max_displacement_A"):
            number(sm[k], k, k in ("stride", "frames"))
        if cfg["methods"][cfg["target"]]["engine"] == "stored":
            raise ValueError("New MD geometries require a live label engine")
    for model in cfg["models"].values():
        if not isinstance(model, dict) or "family" not in model:
            raise ValueError("Each model requires a family")
        if model["family"] == "network":
            fields(model, ["family", "width", "depth", "radial", "angular"], ["ridge", "cutoff"])
            if (
                not 2 <= number(model["width"], "width", True) <= 256
                or not 2 <= number(model["radial"], "radial", True) <= 64
                or number(model["depth"], "depth", True) > 5
                or type(model["angular"]) != bool
            ):
                raise ValueError("Invalid network parameters")
            number(model.get("cutoff", cfg["cutoff"]), "network cutoff")
            number(model.get("ridge", 0.0001), "ridge")
            continue
        fields(model, ["family", "width"], ["steps"])
        if model["family"] not in ("pair", "nep", "qnep", "mace", "mace_les"):
            raise ValueError("Unsupported model family")
        if not 2 <= number(model["width"], "width", True) <= 256:
            raise ValueError("width must be 2 to 256")
        if model["family"] != "pair":
            steps = number(model.get("steps"), "steps", True)
            if model["family"] in ("nep", "qnep") and steps % 50:
                raise ValueError("NEP generations must be a multiple of 50")
        elif "steps" in model:
            raise ValueError("Pair regression is solved directly")
    fields(cfg["accuracy"], ["energy_meV_atom", "force_meV_A", "worst_meV_A", "method_fraction"])
    for key, val in cfg["accuracy"].items():
        number(val, key)
    if cfg["accuracy"]["method_fraction"] > 1:
        raise ValueError("Method error fraction must be at most one")
    b = cfg["budget"]
    fields(b, ["calibration", "rounds", "batch", "max_calls", "stop_when_met"])
    for key in ("calibration", "rounds", "batch", "max_calls"):
        number(b[key], key, True)
    if b["calibration"] < 2 or type(b["stop_when_met"]) != bool:
        raise ValueError(
            "Use at least two calibration frames per system and a boolean stopping flag"
        )
    number(cfg["cutoff"], "cutoff")
    number(cfg["radius"], "radius")
    number(cfg["seed"], "seed", True)


def gpu_needed(cfg):
    return any(m["engine"] not in ("stored", "morse") for m in cfg["methods"].values()) or any(
        m["family"] not in ("pair", "network") for m in cfg["models"].values()
    )


def read_config(config):
    config = Path(config).resolve()

    if config.suffix.lower() == ".json":
        import json

        def unique(pairs):
            mapping = dict(pairs)
            if len(mapping) != len(pairs):
                raise ValueError("Duplicate JSON keys in study")
            return mapping

        return json.loads(config.read_text(), object_pairs_hook=unique)

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = super().construct_mapping(node, deep=deep)
            if len(result) != len(node.value):
                raise ValueError("Duplicate YAML keys in study")
            return result

    try:
        cfg = yaml.load(config.read_text(), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid study YAML: {exc}") from exc
    return cfg
