"""Time forward and parameter gradients on verified training frames only."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from compact_mlff.auto.decision import verify_auto
from compact_mlff.auto.neural import geometry, graph, restore
from compact_mlff.study.bundle import device
from compact_mlff.study.inputs import load_inputs
from compact_mlff.study.storage import read
from compactops import Batch, evaluate, prepare


def benchmark(model, frames, backend, dev, repeats):
    net = restore(model, dev)
    graphs = [
        graph(geometry(f.atoms, model["prior"]), dev, torch.float64) for f in frames
    ]
    batch = Batch.pack(graphs)

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def timing(fn):
        for _ in range(3):
            fn()
        sync()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            sync()
            samples.append(1000 * (time.perf_counter() - start))
        return statistics.median(samples)

    def objective(e, f, s):
        loss = e.mean() / len(f) + f.square().mean()
        if s is not None:
            loss = loss + s.square().mean()
        gradients = torch.autograd.grad(loss, tuple(net.parameters()))
        return [
            e.detach(),
            f.detach(),
            *([s.detach()] if s is not None else []),
            *gradients,
        ]

    def serial():
        e, f, s = zip(*(net(g, True) for g in graphs), strict=True)
        return objective(
            torch.stack(e), torch.cat(f), None if s[0] is None else torch.stack(s)
        )

    base = serial()
    row = dict(frames=len(frames), edges=len(batch.i), serial_ms=timing(serial))
    for key in ["torch", "cuda"] if backend == "cuda" else ["torch"]:

        def build():
            return prepare(net, batch, key)

        cache = build()

        def packed():
            return objective(*evaluate(net, cache, True))

        delta = []
        for a, b in zip(packed(), base, strict=True):
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
            delta.append(float((a - b).abs().max()))
        row[key] = dict(
            prepare_ms=timing(build),
            cached_ms=timing(packed),
            cache_bytes=cache.size(),
            max_abs_by_output=delta,
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.frames, args.repeats) < 1 or (args.native and args.gpu is None):
        parser.error("Use positive counts and select a GPU for native operators")
    verify_auto(args.study)
    protocol = read(args.study / "protocol.json")
    _, frames, plan = load_inputs(args.config, check_engines=False)
    if plan["files"] != protocol["inputs"]:
        raise ValueError("Mismatched campaign inputs")
    pool = {f.id: f for f in frames if f.role == "pool"}
    selected = [pool[k] for k in protocol["train"][: args.frames]]
    dev = "cuda" if args.gpu is not None else "cpu"
    with device(args.gpu):
        for path in sorted((args.study / "round-0").glob("*.json")):
            m = read(path)["result"]["model"]
            result = benchmark(
                m, selected, "cuda" if args.native else "torch", dev, args.repeats
            )
            print(json.dumps({path.stem: result}), flush=True)


if __name__ == "__main__":
    main()
