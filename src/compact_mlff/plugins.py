"""Version 1 extension API. Only explicitly selected, installed entry points run."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from dataclasses import dataclass
from importlib import metadata
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Protocol

STAGES = ("generation", "acquisition", "reference", "model")
GROUP = "compact_mlff.v1."


@dataclass(frozen=True)
class Candidate:
    """Read-only inputs to a ranking policy. Larger returned scores win."""

    stage: str
    id: str
    metrics: Mapping[str, object]
    options: Mapping[str, object]


class Scorer(Protocol):
    def __call__(self, candidate: Candidate, /) -> float: ...


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze, value))
    return value


def _entries(stage):
    return metadata.entry_points(group=GROUP + stage)


def _info(ep):
    return dict(name=ep.name, distribution=ep.dist.name, version=ep.dist.version, entry=ep.value)


def discover():
    """Inspect installed metadata without importing plugin modules."""
    return {
        stage: sorted(
            (_info(e) for e in _entries(stage)), key=lambda e: (e["name"], e["distribution"])
        )
        for stage in STAGES
    }


def _entry(stage, name):
    matches = [e for e in _entries(stage) if e.name == name]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one installed {stage} plugin named {name!r}, found {len(matches)}"
        )
    return matches[0]


def validate(cfg, *, standalone=False, check_installed=True):
    requested = cfg.get("plugins", {})
    available = {"generation"} if standalone else set(STAGES)
    if not isinstance(requested, dict) or set(requested) - available:
        raise ValueError(f"Supported plugin stages: {sorted(available)}")
    for stage, spec in requested.items():
        if (
            not isinstance(spec, dict)
            or set(spec) - {"name", "options"}
            or not isinstance(spec.get("name"), str)
            or not spec["name"]
            or not isinstance(spec.get("options", {}), dict)
        ):
            raise ValueError(f"Invalid {stage} plugin specification")
        json.dumps(spec, allow_nan=False)
        if stage == "generation" and "generation" not in cfg:
            raise ValueError("The generation plugin requires generation settings")
        if stage == "reference" and ("fidelity" in cfg or len(cfg["methods"]) < 2):
            raise ValueError("Reference ranking requires fixed calibration with multiple methods")
        if check_installed:
            _entry(stage, spec["name"])


def _load(ep, stage):
    try:
        callback = ep.load()
    except Exception as exc:
        raise ValueError(f"Cannot load {stage} plugin {ep.name}: {exc}") from exc
    if not callable(callback):
        raise ValueError(f"Plugin {ep.name} is not callable")
    return callback


def resolve(cfg, stage):
    """Bind a policy to a stage. Never accept arbitrary file/module paths."""
    spec = cfg.get("plugins", {}).get(stage)
    if spec is None:
        return None
    ep = _entry(stage, spec["name"])
    callback = _load(ep, stage)
    options = _freeze(spec.get("options", {}))

    def score(identifier, metrics):
        try:
            value = callback(Candidate(stage, identifier, _freeze(metrics), options))
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("Expected a finite real score")
            return float(value)
        except Exception as exc:
            raise ValueError(f"{stage} plugin {ep.name} failed for {identifier}: {exc}") from exc

    return score


def identities(cfg):
    """Record provenance in contracts for restart. Verification needs no plugin import."""
    info = {}
    for stage, spec in cfg.get("plugins", {}).items():
        ep = _entry(stage, spec["name"])
        module = inspect.getmodule(_load(ep, stage))
        source = getattr(module, "__file__", None)
        if not source:
            raise ValueError(f"Unable to fingerprint {stage} plugin")
        info[stage] = dict(
            _info(ep), module_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest()
        )
    return info
