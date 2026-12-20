"""Collect hash-verified study evidence and print a paired comparison."""

from pathlib import Path
from statistics import mean, median

from compact_mlff.data.split import sha256
from compact_mlff.study.storage import read, write

from common import ROOT

DEST = Path("evidence/capacity")


def collect():
    outcomes = {}
    refs = {}
    for gpu in range(2):
        base = Path(f"runs/capacity{gpu}")
        protocol = read(base / "protocol.json")
        cache = read("runs/full_cache/protocol.json", protocol["cache"])
        archives = read(base / "archives.json")
        if cache["ids"]["valid"] != archives["validation"]:
            raise ValueError("Archived validation mismatch")
        if sha256(ROOT / "src/compact_mlff/latent/model.py") != protocol["latent"]:
            raise ValueError("Model changed")
        for name, digest in protocol["hashes"].items():
            if sha256(name) != digest:
                raise ValueError(name)
        fits = read(base / "fits.json")
        md = read(base / "complete.json")
        mace = read(base / "mace.json")
        if mace["model"] != archives["models"]["mace"]["model"]:
            raise ValueError("MACE checkpoint changed")
        refs[gpu] = {
            "mace": mace,
            "protocol": protocol,
            "fits": fits,
            "trajectories": md,
        }
        for name in protocol["plan"][str(37123 + gpu)]:
            key = f"{name}-{37123 + gpu}"
            folder = base / key
            row = {p[:-5]: read(folder / p, h) for p, h in fits[key].items()}
            if sha256(folder / "model.pt") != row["fit"]["model"]:
                raise ValueError(key)
            row["md"] = []
            if name in ("xs", "m", "moe"):
                for k in (0, 7):
                    p = f"{key}/md-{k}/result.json"
                    row["md"].append(read(base / p, md[p]))
            outcomes[key] = row
        write(DEST / "archives.json", archives)
        write(DEST / "cache.json", cache)
    write(DEST / "protocols.json", refs)
    write(DEST / "outcomes.json", outcomes)


def table():
    rows = read(DEST / "outcomes.json")
    refs = read(DEST / "protocols.json")
    for name in ["xs", "s", "m", "moe", "l", "xl"]:
        pair = [rows[f"{name}-{seed}"] for seed in (37123, 37124)]
        fit = [r["fit"] for r in pair]
        diag = [r["diagnostics"] for r in pair]
        e = mean(r["energy_meV_atom"] for r in fit)
        f = mean(r["force_eV_A"] for r in fit)
        direct = mean(median(r["direct_ms"]) for r in diag)
        replay = mean(median(r["replay_ms"]) for r in diag)
        md = [t for r in pair for t in r["md"]]
        passed = sum(t["steps"] == 2000 and not t["failure"] for t in md)
        status = f"{passed}/{len(md)}" if md else "—"
        print(
            f"| {name} | {fit[0]['parameters']:,} | {e:.3f} | {f:.5f} | {direct:.3f} | {replay:.3f} | {status} |"
        )
        for d in diag:
            quiet = sum(v["quiet_both"] for v in d["channels"].values())
            print(
                "quiet",
                quiet,
                "of",
                sum(v["width"] for v in d["channels"].values()),
                "base",
                round(d["base_force_rmse"], 5),
                "ablated",
                {k: round(v["force_rmse"], 5) for k, v in d["ablation"].items()},
            )
            if "routing" in d:
                print(d["routing"])
        if md:
            print(
                "last K",
                [round(t["samples"][-1][1]) if t["samples"] else None for t in md],
            )
    print("MACE", mean(median(v["mace"]["direct_ms"]) for v in refs.values()))


if __name__ == "__main__":
    collect()
    table()
