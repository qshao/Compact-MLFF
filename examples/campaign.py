"""Create a local end-to-end synthetic study and LAMMPS campaign."""

import argparse
import json
from pathlib import Path

from compact_mlff import api
from portable import make


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "lmp", "plugin"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root = args.output
    make(root, "solid")
    if not api.ingest(root / "recipe.json", root / "data")["ready"]:
        raise ValueError("Synthetic import failed")
    recipe = json.loads((root / "recipe.json").read_text())
    policy = dict(
        study="data/study.yaml",
        lmp=str(args.lmp.resolve()),
        plugin=str(args.plugin.resolve()),
        search=dict(
            epochs=[1, 2],
            seeds=[17, 41],
            repeats=3,
            candidates=3,
            attempts=3,
            md=dict(steps=10, dt_fs=0.1, temperature_K=10),
            objective="memory",
        ),
        start="first",
        radius=0.0001,
        spread_meV_A=10000,
        steps=20,
        segments=2,
        temperature_K=50,
        epochs=4,
        max_labels=2,
        max_cost=4,
        reference=dict(engine="morse", cost=1, settings=recipe["settings"]),
    )
    (root / "campaign.json").write_text(json.dumps(policy, indent=2) + "\n")


if __name__ == "__main__":
    main()
