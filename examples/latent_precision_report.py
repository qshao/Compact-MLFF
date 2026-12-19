"""Format checked precision benchmark records without importing PyTorch."""

import argparse
from pathlib import Path
from statistics import median

from compact_mlff.study.storage import read


def report(root):
    protocol = read(root / "protocol.json")
    hashes = read(root / "complete.json")
    if set(hashes) != set(protocol["models"]):
        raise ValueError("Incomplete model matrix")
    yield "# Precision results on " + (protocol["gpu"] or "CPU")
    yield ""
    yield "Differences use the same weights in FP64 as the reference. Speed is the median time ratio for five-call blocks. Stress and force maxima cover all components. Δ drift is the largest absolute deviation in energy change per atom across 17 NVE steps."
    yield ""
    yield "| Model | Precision | ms/call | Speed | Max ΔE (meV/atom) | Force RMS Δ (eV/Å) | Max ΔF (eV/Å) | Max Δstress (eV/Å³) | Δ drift (meV/atom) | O–H retained |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    for name in ["local", "charge", "dispersion", "both", "full"]:
        results = read(root / f"{name}.json", hashes[name])
        ref = results["fp64"]
        for mode in ["fp64", "neural32", "mesh32", "fp32"]:
            r = results[mode]
            if len(r["ms"]) != 8 or len(r["drift"]) != 17:
                raise ValueError("Missing timing or MD data")
            dt = median(r["ms"])
            drift = max(
                abs(x - y) for x, y in zip(r["drift"], ref["drift"], strict=True)
            )
            yield (
                f"| {name} | {mode} | {dt:.2f} | {median(ref['ms']) / dt:.3f}× | "
                f"{r['energy_max_meV_atom']:.3g} | {r['force_rmse']:.3g} | {r['force_max']:.3g} | "
                f"{r['stress_max']:.3g} | {drift:.3g} | {r['topology']} |"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print("\n".join(report(p.parse_args().folder)))
