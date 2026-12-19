"""Exercise the published CPU walkthroughs from a user's working directory."""

import json
import shutil
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("name", ["first_study", "materials"])
def test_walkthrough(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(EXAMPLES / "materials.py", tmp_path / "materials.py")
    notebook = json.loads((EXAMPLES / f"{name}.ipynb").read_text())
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), name, "exec"), namespace)
    if name == "materials":
        from compact_mlff.study.evidence import verify

        for system in ("water", "copper"):
            assert verify(namespace["work"] / system / "replay")["verified"]
    else:
        assert namespace["summary"]["status"] == "SYNTHETIC_MATCH"
