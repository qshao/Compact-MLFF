"""Paired repetitions on the tuning frame. Never changes the locked choice."""

from pathlib import Path
import fcntl
import numpy as np
from ..physics.base import content_hash
from ..study.bundle import device as lease
from ..study.storage import inventory, read, write
from ..study.inputs import load_inputs
from ..science.workflow import stage
from .measure import profile
from .workflow import verify_auto


def retime(config, run, out, *, gpu=None, blocks=6, repeats=50, resume=False):
    from .neural import NeuralCalculator
    import torch

    run, out = Path(run), Path(out)
    if blocks < 2 or repeats < 3 or out.resolve().is_relative_to(run.resolve()):
        raise ValueError("Use a separate folder and repeated measurement blocks")
    selection = verify_auto(run)
    c = read(run / "protocol.json")
    cfg, frames, plan = load_inputs(Path(config), check_engines=False)
    if cfg != c["policy"] or plan["files"] != c["inputs"]:
        raise ValueError("Campaign inputs changed")
    valid = next(f for f in frames if f.id == c["tune"][0])
    models = {}
    p = c["auto"]
    rows = read(run / "finalists.json")["result"]["rows"]
    for row in rows:
        k = row["name"]
        if k == "compressed":
            from .neural import payload, restore

            parent = models.get("distilled", models["student"])
            model = payload(restore(parent).float())
        elif k in ("student", "distilled"):
            model = read(run / "trials" / f"{k}-{p['seeds'][0]}.json")["result"][
                "model"
            ]
        else:
            model = read(run / f"round-{len(p['epochs']) - 1}" / (k + ".json"))[
                "result"
            ]["model"]
        if content_hash(model) != row["model"]:
            raise ValueError("Finalist hash mismatch")
        models[k] = model
    if resume and not (out / "timing.json").is_file():
        raise ValueError("Original timing experiment required")
    out.mkdir(exist_ok=resume, parents=True)
    with lease(gpu), (out / "timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dev = "cpu" if gpu is None else "cuda"
        protocol = dict(
            run=selection["protocol"],
            models={k: content_hash(m) for k, m in models.items()},
            gpu=gpu,
            device="cpu" if gpu is None else torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            blocks=blocks,
            repeats=repeats,
            frame=valid.id,
        )
        write(out / "timing.json", protocol)
        if (out / "CONTENTS.json").is_file():
            return verify_timing(out)
        for block in range(blocks):
            order = list(models)
            np.random.default_rng(block).shuffle(order)
            print("Block", block, order, flush=True)
            for key in order:

                def measure(key=key):
                    calc = NeuralCalculator(models[key], dev)
                    return profile(
                        calc, valid.atoms, dev, repeats, c["options"]["dt_fs"], True
                    )

                stage(out / f"{block}-{key}.json", content_hash(protocol), measure)
        write(out / "timing-results.json", summarize(out, protocol))
        write(out / "CONTENTS.json", inventory(out))
        return verify_timing(out)


def summarize(out, c):
    rows = {}
    for name in c["models"]:
        samples = []
        for n in range(c["blocks"]):
            receipt = read(out / f"{n}-{name}.json")
            if receipt["contract"] != content_hash(c) or receipt[
                "digest"
            ] != content_hash(receipt["result"]):
                raise ValueError("Invalid timing receipt")
            samples.append(receipt["result"])
        rows[name] = {
            k: dict(
                median=float(np.median([s[k] for s in samples])),
                range=[min(s[k] for s in samples), max(s[k] for s in samples)],
            )
            for k in (
                "p95_ms",
                "median_ms",
                "steps_per_second",
                "ns_day",
                "peak_gpu_bytes",
            )
        }
    return rows


def verify_timing(out):
    out = Path(out)
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed timing evidence")
    rows = summarize(out, read(out / "timing.json"))
    if read(out / "timing-results.json") != rows:
        raise ValueError("Timing summary mismatch")
    return dict(verified=True, measurements=rows)
