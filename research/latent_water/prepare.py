from pathlib import Path
import sys, time
import torch
from common import ROOT
from compact_mlff.latent import LatentWater, Config, graph
from compact_mlff.latent.experiment import inputs, save, HASHES
from compact_mlff.physics.cache import PhysicsCache
from compact_mlff.physics.d3 import D3Physics
from compact_mlff.study.bundle import device
from compact_mlff.study.storage import read, write
from compact_mlff.data.split import sha256
from decomposition import responses, parity


def prepare(out, dev, n=48, v=12):
    torch.manual_seed(37123)
    frames, offset = inputs(ROOT / "data/normalized/water_v1", n, v)
    model = LatentWater(Config(width=16, rank=1, repulsion=False)).to(dev)
    d3 = PhysicsCache(ROOT / "data/physics_cache/p5_d3_v1", D3Physics())
    write(
        out / "protocol.json",
        dict(
            hashes=HASHES,
            offset=offset,
            d3=d3.fingerprint,
            torch=str(torch.__version__),
            scripts={p: sha256(p) for p in ["decomposition.py", "prepare.py"]},
            ids={
                k: [a.info["config_id"] for a in group] for k, group in frames.items()
            },
        ),
    )
    for role, group in frames.items():
        for num, a in enumerate(group):
            path = out / f"{role}-{num}.pt"
            receipt = path.with_suffix(".json")
            if receipt.exists():
                if read(receipt)["hash"] != sha256(path):
                    raise ValueError("Changed cache")
                continue
            start = time.perf_counter()
            g = graph(a, model.config, dev)
            r = responses(model, g)
            errors = parity(model, g, r) if num == 0 else None
            aux = d3.get(a)
            save(
                path,
                dict(
                    response=r.cpu(),
                    id=a.info["config_id"],
                    d3e=aux.energy_eV,
                    d3f=torch.tensor(aux.forces_eV_per_A),
                ),
            )
            record = dict(
                hash=sha256(path), errors=errors, seconds=time.perf_counter() - start
            )
            write(receipt, record)
            if num % 10 == 0:
                print(role, num, record, flush=True)


if __name__ == "__main__":
    cpu = "--cpu" in sys.argv
    with device(None if cpu else 0):
        prepare(
            Path("runs") / sys.argv[1],
            "cpu" if cpu else "cuda",
            *([1, 1] if cpu else []),
        )
