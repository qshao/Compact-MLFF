"""Trusted adapter examples for small CPU test cases."""

import numpy as np
from ase.calculators.morse import MorsePotential
from ase.io import iread
from compact_mlff.study.design import fit, PairCalculator
from compact_mlff.portable.checks import evaluate
from types import SimpleNamespace


def reader(path, options):
    yield from iread(path, format="extxyz")


def calculator(options):
    return MorsePotential(**options)


def trainer(pool, options):
    frames = [SimpleNamespace(id=str(k), atoms=a) for k, a in enumerate(pool)]
    labels = {
        f.id: dict(energy=f.atoms.get_potential_energy(), forces=f.atoms.get_forces())
        for f in frames
    }
    return PairCalculator(
        fit(
            frames,
            labels,
            sorted({int(z) for a in pool for z in a.numbers}),
            options.get("cutoff", 3.5),
            8,
        )
    )


def check(cases, calc, options):
    return max(np.linalg.norm(evaluate(a, calc)[1].sum(axis=0)) for a in cases)
