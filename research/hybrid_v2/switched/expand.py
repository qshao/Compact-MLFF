"""Complete the ordered grid across every source melt, one probe parent per melt."""

from multiprocessing import get_context

from compact_mlff.study.storage import read, sha256, write

from ..curve_data import train
from .cache import ROUTING
from .ordered import MODES, ROOT, scan


def evaluate(task):
    index, mode, slot = task
    parent = frames[index]
    group = int(parent.info["group_id"])
    fold = next(
        k for k, r in enumerate(scan.records[mode]["folds"]) if group in r["held"]
    )
    scan.parents = {fold: parent}
    scan.OUT = ROOT / f"melt-{group}"
    name = f"fold-{fold}-{mode}.json"
    if slot == 0:
        write(
            scan.OUT / name,
            read(ROOT / name, scan.records[mode]["folds"][fold]["model"]),
        )
    return scan.job((mode, fold, slot))


if __name__ == "__main__":
    frames = train("mgcl2")
    protocol = read(ROUTING / "protocol.json")
    if [a.info["config_id"] for a in frames] != protocol["ids"]:
        raise ValueError("Order mismatch")
    scan.records = read(ROOT / "results.json")
    rows = read(ROOT / "scan.json")
    existing = {r["parent"] for r in rows}
    tasks = [
        (idx, m)
        for idx in protocol["parents"]
        if protocol["ids"][idx] not in existing
        for m in MODES
    ]
    write(
        ROOT / "expanded-plan.json",
        {
            "source": sha256(__file__),
            "initial": sha256(ROOT / "scan.json"),
            "scan": sha256(scan.__file__),
            "model": sha256(scan.model.__file__),
            "results": sha256(ROOT / "results.json"),
        },
    )
    with get_context("fork").Pool(12) as pool:
        for slot in range(3):
            rows.extend(
                pool.map(evaluate, [(idx, m, slot) for idx, m in tasks], chunksize=1)
            )
            print(slot, len(rows))
    if len({(r["parent"], r["pair"], r["mode"]) for r in rows}) != 13 * 3 * 4:
        raise ValueError("Incomplete set")
    write(ROOT / "expanded.json", rows)
