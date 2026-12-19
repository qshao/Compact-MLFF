"""Opt-in trusted Python extensions. Discovery imports no extension code."""

from importlib.metadata import entry_points
from ase.calculators.calculator import BaseCalculator
from ..plugins import _info, _load

KINDS = ("reader", "calculator", "trainer", "check")


def entries(kind):
    if kind not in KINDS:
        raise ValueError("Unknown adapter type")
    return entry_points(group="compact_mlff.adapters.v1." + kind)


def catalog():
    return {k: [_info(ep) for ep in entries(k)] for k in KINDS}


def resolve(kind, name):
    matches = [ep for ep in entries(kind) if ep.name == name]
    if len(matches) != 1:
        raise ValueError(f"Install exactly one trusted {kind} named {name}")
    return _load(matches[0], kind), _info(matches[0])


def calculator(kind, name, frames=(), options=None):
    callback, identity = resolve(kind, name)
    if kind == "trainer":
        if not frames or any(a.info.get("role") != "pool" for a in frames):
            raise ValueError("Training requires development pool frames")
        result = callback(frames, options or {})
    elif kind == "calculator":
        result = callback(options or {})
    else:
        raise ValueError("Expected calculator or trainer")
    if not isinstance(result, BaseCalculator):
        raise TypeError("Return an ASE calculator")
    return result, identity
