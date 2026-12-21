"""Collect completed prospective comparisons without opening any raw labels."""

import time
from pathlib import Path

from compact_mlff.study.storage import read, sha256, write

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/hybrid_v2/ms8-prospective-001"
SALTS = {"nacl": "NaCl", "mgcl2": "MgCl₂"}


def verify(base, name):
    report = read(base / f"{name}-results.json")
    folder = base / "fits" / name
    frozen = read(folder / "freeze.json", report["freeze"])
    protocol = read(folder / "protocol.json", frozen["protocol"])
    if protocol["inputs"] != sha256(base / f"{name}-training.json"):
        raise ValueError("Changed training manifest")
    if report["cost"] != frozen["training_cost"]:
        raise ValueError("Changed training costs")
    for arm, cost in {**report["cost"], **report["evaluation"]}.items():
        if len(cost["receipts"]) != (12 if arm == "evaluation" else 8):
            raise ValueError("Incomplete label budget")
        if cost["sha256"] != sha256(base / "datasets" / name / f"{arm}.extxyz"):
            raise ValueError("Changed labels")
    for family in ("automated", "previous"):
        for arm in ("baseline", "ordinary", "targeted"):
            key = f"{family}-{arm}.json"
            fit = read(folder / key, frozen["files"][key])
            if (
                fit["count"] != (256 if arm == "baseline" else 264)
                or fit["min_separation"] < 0.25 - 1e-6
            ):
                raise ValueError("Invalid count or contact constraint")
    return report


def section(name, report):
    endpoint = (
        "maximum stressed atomic error"
        if name == "nacl"
        else "central Mg force-change vector RMSE"
    )
    lines = [
        f"## {SALTS[name]}",
        "",
        f"The endpoint is the {endpoint}. Force errors are in eV/Å and energy errors in meV/atom.",
        "",
    ]
    for arm, cost in {**report["cost"], **report["evaluation"]}.items():
        retry = "" if cost["clean"] else " (retries excluded, timing ineligible)"
        lines.append(
            f"* {arm.capitalize()} used {cost['seconds'] / 3600:.3f} GPU-hours for successful QE calls{retry}."
        )
    for family, title in (("automated", "Primary"), ("previous", "Sensitivity")):
        result = report["results"][family]
        decision = result["decision"]
        outcome = "passed" if decision["pilot_pass"] else "failed"
        lines.extend(
            [
                "",
                f"### {title} comparison {outcome}",
                "",
                f"Targeted additions beat ordinary additions on {decision['wins']}/3 starts. Routine error limits {'held' if decision['routine_stable'] else 'failed'}.",
                "",
                "| Arm | Endpoint | Gain per GPU-hour | Routine RMSE | Routine P95 | All RMSE | All P95 | All max | Energy | Accuracy gates |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for arm in ("baseline", "ordinary", "targeted"):
            model = result["models"][arm]
            gain = decision["gain_per_gpu_hour"].get(arm)
            rate = "—" if gain is None else f"{gain:.5f}"
            ordinary, all_frames = model["ordinary"], model["all"]
            lines.append(
                f"| {arm} | {model['endpoint']:.5f} | {rate} | {ordinary['rmse']:.5f} | {ordinary['p95']:.5f} | {all_frames['rmse']:.5f} | {all_frames['p95']:.5f} | {all_frames['max']:.5f} | {all_frames['energy_meV_atom']:.4f} | {'pass' if model['engineering'] else 'fail'} |"
            )
    lines.extend(
        [
            "",
            f"[Per-start and per-frame errors]({name}-results.json) · [Frozen fits](fits/{name}/freeze.json)",
            "",
        ]
    )
    return lines


def run(base=BASE):
    paths = [base / f"{name}-results.json" for name in SALTS]
    while not all(p.exists() for p in paths):
        time.sleep(60)
    lines = [
        "# MS8 prospective comparison",
        "",
        "Development pilot with three independent starts per salt. The small sample limits inference. No automatic promotion. The final holdouts remain sealed.",
        "",
    ]
    for name in SALTS:
        lines.extend(section(name, verify(base, name)))
    tmp = base / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines))
    write(
        base / "summary.json",
        {**{p.name: sha256(p) for p in paths}, "REPORT.md": sha256(tmp)},
    )
    tmp.replace(base / "REPORT.md")
    print("Verified both comparisons and wrote REPORT.md", flush=True)


if __name__ == "__main__":
    run()
