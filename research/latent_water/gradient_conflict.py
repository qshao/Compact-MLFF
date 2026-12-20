"""First-order gradient interference at the worst atom in each selected training box."""

from pathlib import Path

import torch
from compact_mlff.data.split import sha256
from compact_mlff.latent import Config, graph
from compact_mlff.latent.experiment import inputs
from compact_mlff.study.storage import read, write

from common import ROOT
from diagnosis import BASE, OUT
from hybrid import restore
from train_study import residuals


def single(model, row):
    e, f = residuals(model, row, True, False)
    losses = f.square().mean(1)
    idx = int(losses.detach().argmax())
    spike = losses[idx] / len(f)
    params = tuple(model.parameters())

    def gradient(term):
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        return torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for g, p in zip(grads, params, strict=True)
            ]
        )

    g = gradient(spike)
    others = gradient(losses.mean() - spike)
    energy = gradient(16 * e.square())
    total = g + others + energy

    def cosine(a, b):
        return float(torch.nn.functional.cosine_similarity(a, b, dim=0))

    return {
        "atom": idx,
        "spike_norm": float(g.norm()),
        "others_norm": float(others.norm()),
        "energy_norm": float(energy.norm()),
        "cos_others": cosine(g, others),
        "cos_force": cosine(g, g + others),
        "cos_total": cosine(g, total),
        "cos_force_tail": cosine(
            g, gradient(0.9 * losses.mean() + 0.1 * losses.topk(10).values.mean())
        ),
        "cos_total_tail": cosine(
            g,
            gradient(
                16 * e.square()
                + 0.9 * losses.mean()
                + 0.1 * losses.topk(10).values.mean()
            ),
        ),
    }


def run():
    selections = read(OUT / "before.json")
    path = BASE / "model.pt"
    if sha256(path) != read(OUT / "protocol.json")["model"]:
        raise ValueError("Changed baseline")
    model = restore(path).model
    train = inputs(ROOT / "data/normalized/water_v1", 1270, 1)[0]["train"]
    result = {}
    for role in ("hard", "other"):
        records = []
        for idx in selections[role][:16]:
            atom = train[idx]
            p = Path("runs/full_cache") / f"train-{idx}.pt"
            if read(p.with_suffix(".json"))["hash"] != sha256(p):
                raise ValueError("Changed training response")
            saved = torch.load(p, weights_only=True, map_location="cpu")
            if saved["id"] != atom.info["config_id"]:
                raise ValueError("Incorrect split")
            x, c, z, (i, j, s), _ = graph(atom, Config())
            row = (
                x,
                c,
                z,
                i,
                j,
                s,
                saved["response"],
                x.new_tensor(atom.get_potential_energy()),
                x.new_tensor(atom.arrays["force"]),
                None,
                None,
            )
            d = single(model, row)
            records.append({"id": saved["id"], **d})
        if role == "hard" and [r["atom"] for r in records] != selections["atoms"]:
            raise ValueError("Different worst atoms")
        result[role] = records
        print(
            role, {k: sum(r[k] < 0 for r in records) for k in d if k.startswith("cos")}
        )
    write("evidence/hybrid/gradients.json", result)


if __name__ == "__main__":
    run()
