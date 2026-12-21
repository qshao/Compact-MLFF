"""Create independent conformer and packing seeds for molecular validation."""

from pathlib import Path

from compact_mlff.study.storage import read

from salts import MATERIALS, build

ROOT = Path(__file__).resolve().parents[2] / "runs/molten_salt/inputs-003"
if __name__ == "__main__":
    for m in MATERIALS:
        if m.stage < 5 or m.split != "pool":
            continue
        seed = 8400 + m.stage
        path = ROOT / m.name / str(seed)
        if path.exists():
            if read(path / "manifest.json")["seed"] != seed:
                raise ValueError(path)
        else:
            build(m, seed, ROOT)
