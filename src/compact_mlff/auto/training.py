"""Progressive, restartable AdamW training with a consistent reference curriculum."""

import os, tempfile, time
import numpy as np
import torch
from .neural import Residual, graph, payload
from ..physics.base import content_hash


def atomic_save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        torch.save(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def train(
    path, spec, prior, train_data, synthetic, budget, seed, device, policy, contract
):
    signature = content_hash(
        [contract, spec, prior, seed, [row["id"] for row in train_data + synthetic]]
    )
    torch.manual_seed(seed)
    net = Residual(spec, prior).to(device=device, dtype=torch.float64)
    opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=1e-5)
    start = 0
    history = []
    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        if ck["signature"] != signature:
            raise ValueError("Changed checkpoint binding")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
        start = ck["epoch"]
    if start > budget:
        raise ValueError("Checkpoint exceeds current rung")
    data = sorted(train_data, key=lambda row: np.mean(row["forces"] ** 2))
    if any(row["role"] != "pool" for row in data) or any(
        r["role"] != "teacher" for r in synthetic
    ):
        raise ValueError("Only training and screened teacher samples allowed")
    records = data + synthetic
    graphs = [graph(r["geom"], device, torch.float64) for r in records]
    y = [
        (
            float(r["energy"]),
            torch.as_tensor(r["forces"], device=device, dtype=torch.float64),
            None
            if r["stress"] is None
            else torch.as_tensor(r["stress"], device=device, dtype=torch.float64),
        )
        for r in records
    ]
    total = policy["epochs"][-1]
    for epoch in range(start, budget):
        begin = time.monotonic()
        fraction = (epoch + 1) / total
        lr = (
            spec["lr"]
            * min(1.0, (epoch + 1) / 2)
            * (0.2 + 0.8 * np.cos(fraction * np.pi / 2) ** 2)
        )
        opt.param_groups[0]["lr"] = float(lr)
        n = min(len(data), max(2, int(np.ceil(len(data) * (0.5 + 2 * fraction)))))
        index = list(range(n))
        if fraction >= 0.25:
            index.extend(range(len(data), len(records)))
        np.random.default_rng(seed + epoch).shuffle(index)
        opt.zero_grad(set_to_none=True)
        totals = []
        for j in index:
            e, f, s = net(graphs[j], True)
            target, force, stress = y[j]
            # Normalize by declared units. Reduce the influence of noisy pseudo-labels.
            losses = [
                ((e - target) / len(f) / policy["energy_scale"]) ** 2,
                ((f - force) / policy["force_scale"]).square().mean(),
            ]
            if stress is not None:
                losses.append(((s - stress) / policy["stress_scale"]).square().mean())
            parts = torch.stack(losses)
            # Bounded inverse RMS balancing with stop-gradient.
            weights = parts.detach().clamp_min(0.01).rsqrt().clamp(0.25, 4.0)
            loss = (parts * weights).sum() * records[j]["weight"] / len(index)
            loss.backward()
            totals.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 2.0, error_if_nonfinite=True
        )
        opt.step()
        history.append(
            dict(
                epoch=epoch + 1,
                lr=float(lr),
                loss=float(torch.stack(totals).sum()),
                grad_norm=float(norm),
                real=n,
                teacher=len(index) - n,
                seconds=time.monotonic() - begin,
            )
        )
        if (epoch + 1) % policy["checkpoint"] == 0 or epoch + 1 == budget:
            atomic_save(
                path,
                dict(
                    signature=signature,
                    epoch=epoch + 1,
                    history=history,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                ),
            )
    return payload(net), history
