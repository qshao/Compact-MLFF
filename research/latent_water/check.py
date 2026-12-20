import sys

from compact_mlff.latent import graph
from compact_mlff.study.bundle import device

from accelerated import Engine
from common import load


def run(target):
    for name in ("charge", "dispersion", "full"):
        calc, frames = load(target, name)
        m = calc.model
        for a in frames[:2]:
            g = graph(a, m.config, target)
            e, f, _ = m.predict(g)
            for mode in (
                ["cached", "batch", "native"]
                if target == "cuda"
                else ["cached", "batch"]
            ):
                eng = Engine(m, g, mode)
                for replay in [False, True] if mode == "native" else [False]:
                    if replay:
                        eng.capture()
                    y, z = eng.evaluate(g)
                    de, df = float((e.detach() - y).abs()), float((f - z).abs().max())
                    print(name, mode, replay, de, df, flush=True)
                    if not (de < 1e-8 and df < 1e-8):
                        raise ValueError("Failed FP64 parity")


if __name__ == "__main__":
    with device(0 if "--gpu" in sys.argv else None):
        run("cuda" if "--gpu" in sys.argv else "cpu")
