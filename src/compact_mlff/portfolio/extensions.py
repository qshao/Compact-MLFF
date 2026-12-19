"""Explicit, versioned installed extensions. Never import code from a recipe."""

import shutil
from importlib import metadata
from importlib.util import find_spec

import numpy as np

from ..study.schema import fields, number


def entry(kind, name):
    matches = list(metadata.entry_points(group="compact_mlff.v1." + kind, name=name))
    if len(matches) != 1:
        raise ValueError(f"Install exactly one {kind} extension named {name}")
    return matches[0]


def manifest(p):
    selected = {}
    for kind, key in (("backend", "backends"), ("observable", "observables")):
        for name, raw in p.get(key, {}).items():
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or not isinstance(raw, dict)
            ):
                raise ValueError("Expected an installed extension name and mapping")
            if kind == "observable":
                fields(raw, ["half_width"], ["options"])
                number(raw["half_width"], "half_width")
            ep = entry(kind, name)
            selected[kind + "/" + name] = dict(
                target=ep.value, distribution=ep.dist.name, version=ep.dist.version
            )
    return selected


def dependencies(p):
    missing = []
    if "search" in p and find_spec("torch") is None:
        missing.append("From the source tree run python -m pip install '.[neural]'")
    tools = {
        key: shutil.which(key)
        for key in ["cmake", "mpicxx", "lmp", "nvcc", "pw.x", "xtb", "systemd-run"]
    }
    if p.get("gpu") is not None and not tools["systemd-run"]:
        missing.append("Configure systemd user services for GPU jobs")
    return dict(required_actions=missing, detected=tools, extensions=manifest(p))


def series(frames, policy):
    from .statistics import estimate

    checks = {}
    for name, raw in policy.items():
        fn = entry("observable", name).load()
        x = [float(fn(a.copy(), raw.get("options", {}))) for a in frames]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite observable")
        checks[name] = estimate(x, raw["half_width"])
    return checks
