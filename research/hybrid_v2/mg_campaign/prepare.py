"""One fresh prospective pilot. Keep every time point and fail closed on unsafe geometry."""

import liquid
import numpy as np

from compact_mlff.study.storage import read, sha256, write

from . import plan, sample
from .plan import OUT, SEEDS, TIMES, atoms, fingerprint, record


def prepare():
    sample.setup()
    check = read(OUT / "checks.json")
    frozen = read(OUT / "freeze.json", check["freeze"])
    recipe = read(OUT / "training.json", frozen["training"])
    if (
        check["prepare"] != sha256(__file__)
        or recipe["seeds"] != list(SEEDS)
        or recipe["times"] != list(TIMES)
    ):
        raise ValueError("Changed protocol")
    known = {fingerprint(a) for a in plan.train("mgcl2")}
    for r in recipe["rows"] + read(plan.CORNERS / "plan.json")["rows"]:
        known.add(fingerprint(atoms(r)))
    sources = {}
    rows = []
    failed = []
    for seed in SEEDS:
        src = sample.MD / f"{seed}.json"
        receipt = read(src)
        if (
            receipt["seed"] != seed
            or receipt["checks"] != sha256(OUT / "checks.json")
            or receipt["sampler"] != sha256(sample.__file__)
            or receipt["engine"] != sha256(sample.mixtures.__file__)
        ):
            raise ValueError("Sampling provenance")
        sources[str(seed)] = sha256(src)
        screen = read(
            liquid.TRIAL / "mgcl2" / str(seed) / "screen.json", receipt["screen"]
        )
        _, a, seq, files = liquid.trajectory("mgcl2", seed)
        if screen["source"] != files or not screen["passed"]:
            failed.append([seed, "liquid"])
            continue
        for t, radius in zip(TIMES, recipe["stress"], strict=True):
            (snap,) = [s for s in seq if s["step"] == t]
            a.positions[:] = snap["x"]
            a.wrap()
            try:
                b, meta = plan.compressed(a, radius)
                d = a.get_all_distances(mic=True)
                np.fill_diagonal(d, np.inf)
                if d.min() < 1.85:
                    raise ValueError("Parent contact")
            except ValueError as e:
                failed.append([seed, t, str(e)])
                continue
            for variant, obj in (("ordinary", a), ("targeted", b)):
                fp = fingerprint(obj)
                if fp in known:
                    raise ValueError("Repeated geometry")
                known.add(fp)
                row = record(
                    obj, f"eval-{seed}-{t}-{variant}", "evaluation", seed, t, variant
                )
                row.update(**meta)
                rows.append(row)
    dataset = {
        "freeze": check["freeze"],
        "sources": sources,
        "rows": rows,
        "failed": failed,
        "code": sha256(__file__),
    }
    if failed or len(rows) != 24:
        write(OUT / "excluded.json", dataset)
        raise ValueError(failed)
    write(OUT / "evaluation.json", dataset)
    print("Frozen", len(rows))


if __name__ == "__main__":
    prepare()
