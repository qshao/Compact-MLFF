"""Regression checks for the optional fixed-geometry training path."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_runtime import model, sample

from compact_mlff.auto.neural import geometry, graph, restore
from compact_mlff.auto.policy import settings
from compact_mlff.auto.training import train
from compactops import Batch, evaluate, periodic_edges, prepare
from compactops.__main__ import check


def test_adjoint():
    check("cpu")


def test_images():
    cell = torch.eye(3, dtype=torch.float64) * 10
    x = cell.new_tensor([[0.2, 0, 0], [9.7, 0, 0], [4, 0, 0]])
    i, j, v = periodic_edges(x, cell, 3.0)
    assert i.tolist() == [0, 1] and j.tolist() == [1, 0]
    torch.testing.assert_close(v, cell.new_tensor([[-0.5, 0, 0], [0.5, 0, 0]]))
    with pytest.raises(ValueError):
        periodic_edges(x, cell, 5.0)
    with pytest.raises(ValueError):
        periodic_edges(x, cell + 1, 3.0)
    with pytest.raises(ValueError):
        periodic_edges(x * 0, cell, 3.0)


def data(m):
    a = sample()
    a.positions[1] = [0.55, 0.1, 0]
    b = a[:2]
    b.positions[1] = [4.5, 0, 0]
    return [geometry(t, m["prior"]) for t in [a, b, sample()]]


@pytest.mark.parametrize("family", ["radial", "angular", "message"])
@pytest.mark.parametrize("periodic", [True, False])
def test_gradients(family, periodic):
    m = model(family)
    raw = data(m)
    if not periodic:
        m["prior"]["periodic"] = False
        for g in raw:
            g.update(volume=None, ec=0.125, fc=g["fc"] + 0.001)
    net = restore(m)
    gs = [graph(t, "cpu", torch.float64) for t in raw]
    b = Batch.pack(gs)
    cache = prepare(net, b)

    def probe(e, f, s):
        value = e.sum() + f.square().sum()
        if s is not None:
            value = value + s.square().sum()
        return [
            e,
            f,
            *([s] if periodic else []),
            *torch.autograd.grad(value, tuple(net.parameters())),
        ]

    a = probe(*evaluate(net, cache, True))
    e, f, s = zip(*(net(g, True) for g in gs), strict=True)
    ref = probe(torch.stack(e), torch.cat(f), torch.stack(s) if periodic else None)
    for x, y in zip(a, ref, strict=True):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
    b.v.add_(0.1)
    with pytest.raises(ValueError, match="Stale"):
        evaluate(net, cache)
    with pytest.raises(ValueError, match="FP64"):
        prepare(net.float(), b)


def test_resume(tmp_path):
    m = model("message")
    rows = [
        dict(
            id=str(i),
            role="pool",
            geom=g,
            energy=i * 0.1,
            forces=g["fc"] + 0.1 * i,
            weight=0.5 + i,
            stress=np.eye(3) * 0.05 if i % 2 == 0 else None,
        )
        for i, g in enumerate(data(m))
    ]
    teacher = [dict(rows[0], role="teacher", id="extra")]

    def fit(name, ops, budget):
        p = settings(dict(epochs=[1, 5], physical_penalty=0.1, compactops=ops))
        p["curation"] = {}
        return train(
            tmp_path / name,
            m["spec"],
            m["prior"],
            rows,
            teacher,
            budget,
            17,
            "cpu",
            p,
            "constant",
        )

    a, ha = fit("serial", None, 5)
    cfg = dict(backend="auto", batch_size=2)
    fit("packed", cfg, 2)
    b, hb = fit("packed", cfg, 5)
    np.testing.assert_allclose(
        [h["loss"] for h in ha], [h["loss"] for h in hb], rtol=1e-10
    )
    for k, v in a["weights"].items():
        np.testing.assert_allclose(v, b["weights"][k], atol=1e-12)
    with pytest.raises(ValueError, match="binding"):
        fit("packed", None, 5)
    with pytest.raises(ValueError, match="cache_bytes"):
        fit("limit", dict(cache_bytes=1), 1)
    with pytest.raises(ValueError, match="CUDA"):
        fit("graph", dict(graph=True), 1)


@pytest.mark.parametrize(
    "cfg",
    [
        {"batch_size": True},
        {"graph": "yes"},
        {"backend": "mixed"},
        {"cache_bytes": -1},
        {"other": 0},
    ],
)
def test_policy(cfg):
    with pytest.raises(ValueError, match="compactops"):
        settings(dict(compactops=cfg))
