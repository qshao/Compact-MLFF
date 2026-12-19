"""Run after installing the example distribution. Supply a new directory."""

import argparse
import json
from pathlib import Path

import yaml

from compact_mlff.api import audit, initialize, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(parents=True)
    initialize(root / "inputs", "demo")
    path = root / "inputs/study.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["plugins"] = {"acquisition": {"name": "novelty", "options": {"bonus": 0.5}}}
    path.write_text(yaml.safe_dump(cfg))
    out = root / "result"
    run(path, out)
    print(audit(out))
    row = json.loads((out / "report.json").read_text())["history"][0]["acquired"][0]
    assert row["score"] == row["default_score"] + 0.5 * row["novel_fraction"]
    print(json.loads((out / "contract.json").read_text())["plugins"])


if __name__ == "__main__":
    main()
