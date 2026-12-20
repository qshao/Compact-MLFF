"""Numerical guards for the MD benchmark and shared MACE neighbor adapter."""

import numpy as np
import pytest
import torch

from matched_md import MaceEngine
from matched_report import validate


class Pair:
    @staticmethod
    def evaluate(batch):
        x = batch["positions"].requires_grad_()
        i, j = batch["edge_index"]
        v = x[j] - x[i] + batch["shifts"]
        e = v.square().sum() / 4
        return e.detach(), -torch.autograd.grad(e, x)[0]


def test_mace_edges():
    x = torch.tensor([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]], dtype=torch.float64)
    cell = 10 * torch.eye(3, dtype=x.dtype)
    ij = torch.tensor([0, 1])
    shifts = torch.tensor([[-1.0, 0, 0], [1.0, 0, 0]], dtype=x.dtype)
    model = Pair()
    model.batch = {}
    engine = MaceEngine(
        model, (x, cell, None, (ij, ij.flip(0), shifts), None), "native"
    )
    e, f, d = engine.step(x)
    assert e == 0.5 and d == 1 and f[0, 0] == -1
    engine.update_edges((ij, ij.flip(0), shifts * 0))
    e, f, d = engine.step(x)
    assert e == 40.5 and d == 9 and f[0, 0] == 9


def test_receipts():
    data = {
        "arm": "hybrid",
        "steps": 2000,
        "atoms": 192,
        "peak_bytes": 4,
        "rebuilds": 1,
        "checks": [[0] * 3] * 3,
        "temperature_K": [300] * 21,
        "delta_meV_atom": np.arange(21) * 0.025,
        "block_seconds": [1.0] * 20,
        "seconds": 20.0,
        "ns_day": 2.16,
        "ms_step": 10.0,
        "slope_meV_atom_ps": 1.0,
    }
    validate(data, 64, "hybrid")
    for k, v in [
        ("checks", [[1] * 3] * 3),
        ("steps", 1999),
        ("block_seconds", [1] * 19),
    ]:
        with pytest.raises(ValueError):
            validate({**data, k: v}, 64, "hybrid")
    with pytest.raises(AssertionError):
        validate({**data, "ns_day": 21.6}, 64, "hybrid")


def test_published_tables():
    from pathlib import Path
    import json
    from matched_report import tables

    here = Path(__file__).resolve().parent
    records = json.loads((here / "evidence/matched_md/results.json").read_text())
    for size, group in records.items():
        for arm in ("hybrid", "mace", "cueq"):
            validate(group["results"][arm], int(size), arm)
    assert tables(records) in (here / "MATCHED_MD.md").read_text()
