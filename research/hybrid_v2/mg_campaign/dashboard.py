"""Generate the local interactive study summary from verified evidence."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def build(root, tag=None):
    def load(name):
        return json.loads((root / name).read_text())

    tag = tag or load("manifest.json")["tag"]
    keys = ["ordinary", "targeted", "pair_change_rmse"]

    def compact(data):
        return {model: {k: v[k] for k in keys} for model, v in data.items()}

    test = load("independent.json")
    data = {
        "primary": test["primary"],
        "reference": test["reference"],
        "sets": {
            "independent": compact(test["results"]),
            "development": compact(load("fits/results.json")),
        },
        "md": load(f"scaling/{tag}/2000steps/audit.json")["results"],
        "liquid": load("liquid/summary.json"),
    }
    for n, row in data["md"].items():
        diagnostic = load(f"scaling/{tag}/2000steps/mpa32/{n}/result.json")
        row["mpa32"] = {
            "ms_step": diagnostic["ms_step"],
            "peak_meV_atom": diagnostic["peak_meV_atom"],
            "ns_day": 0.0864 * 1000 / diagnostic["ms_step"],
        }
        row["speedup"]["mpa32"] = row["mpa"]["ms_step"] / diagnostic["ms_step"]
    for seed in ("9791", "9792", "9793"):
        data["sets"][seed] = compact(
            {k: v["by_seed"][seed] for k, v in test["results"].items()}
        )
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return (HERE / "report.html.in").read_text().replace("__STUDY__", body)


if __name__ == "__main__":
    (HERE / "report.html").write_text(build(HERE / "evidence"))
