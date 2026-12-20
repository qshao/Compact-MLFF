from pathlib import Path

from compact_mlff.data.split import sha256
from compact_mlff.latent.experiment import inputs, load_calculator
from compact_mlff.study.storage import read

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "runs/latent/study"


def load(device="cpu", name="full", precision="fp64"):
    path = STUDY / name / "model.pt"
    receipt = read(STUDY / "complete.json")["records"][name][0]
    if sha256(path) != read(path.with_name("fit.json"), receipt)["model"]:
        raise ValueError("Changed model")
    frames = inputs(ROOT / "data/normalized/water_v1", 1, 4)[0]["valid"]
    return load_calculator(path, device, precision=precision), frames
