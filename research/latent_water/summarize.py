"""Generate engineering tables only after every expected comparison passes."""

import json
from pathlib import Path
from statistics import median


def table(root):
    yield "## FP64 energy and force timing"
    yield ""
    yield "Times are median milliseconds per call. The ratio compares the original calculator to graph replay."
    yield ""
    yield "| Waters | Original | Cached | Batched | CUDA | Replay | Ratio |"
    yield "|---:|---:|---:|---:|---:|---:|---:|"
    errors = []
    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        result = json.loads((root / "series" / f"{n}.json").read_text())
        if n != result["waters"]:
            raise ValueError("Size mismatch")
        times = []
        for mode in ["original", "cached", "batch", "native", "replay"]:
            blocks = result["ms"][mode]
            if len(blocks) != 6 or not all(0 < x < 1.0e6 for x in blocks):
                raise ValueError("Invalid benchmark")
            times.append(median(blocks))
            pair = result["errors"][mode]
            if not all(0 <= x < 1.0e-8 for x in pair):
                raise ValueError("Failed parity")
            errors.append(pair)
        yield (
            f"| {n:,} | "
            + " | ".join(f"{dt:.2f}" for dt in times)
            + f" | {times[0] / times[-1]:.2f}× |"
        )
    e, f = map(max, zip(*errors))
    yield ""
    yield f"Maximum absolute differences across the table were {e:.3g} eV per box and {f:.3g} eV/Å per force component."
    yield ""
    yield "## Fixed-cell NVE with 64 waters"
    yield ""
    yield "| Method | Steps/s | Ratio | List builds | Max endpoint Δx (Å) | Final temperature (K) | ΔE (meV/atom) |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    md = json.loads((root / "md/compare.json").read_text())
    for mode in ["reference", "eager", "graph", "resident"]:
        t = md[mode]
        if not (
            t["max_dx"] < 1.0e-7
            and len(t["checks"]) == 5
            and all(max(row) < 1.0e-8 for row in t["checks"])
        ):
            raise ValueError("Incorrect trajectory")
        yield f"| {mode} | {t['steps_s']:.2f} | {t['steps_s'] / md['reference']['steps_s']:.2f}× | {t['rebuilds']} | {t['max_dx']:.3g} | {t['temperature']:.1f} | {t['drift_meV_atom']:.4f} |"


if __name__ == "__main__":
    print("\n".join(table(Path("runs"))))
