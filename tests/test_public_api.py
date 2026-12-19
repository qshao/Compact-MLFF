"""Public API and review regressions for the source repository."""

import pytest
import yaml

from compact_mlff import api
from compact_mlff.data.split import sha256
from compact_mlff.study import generation
from compact_mlff.study.inputs import development_path
from compact_mlff.study.storage import inventory, local_payload, read, write


def test_study_api_and_mismatched_contract(tmp_path):
    directory = tmp_path / "demo"
    api.initialize(directory, "demo")
    path = directory / "study.yaml"
    out = tmp_path / "run"
    assert not api.load_inputs(path)[2]["gpu"]
    assert api.run(path, out)["status"] == "SYNTHETIC_MATCH"
    assert api.audit(out)["verified"]
    with api.open_model(out / "model") as calc:
        assert calc.passport["scope"] == "SYNTHETIC_TEST_ONLY"
    model = out / "model"
    data = read(model / "passport.json")
    data["contract"] = "a" * 64
    write(model / "passport.json", data, replace=True)
    for directory in (model, out):
        write(directory / "CONTENTS.json", inventory(directory), replace=True)
    with pytest.raises(ValueError, match="Export differs"):
        api.audit(out)


def test_resume_requires_original_folder(tmp_path):
    api.initialize(tmp_path / "inputs", "demo")
    with pytest.raises(ValueError, match="Missing original"):
        api.run(tmp_path / "inputs/study.yaml", tmp_path / "missing", resume=True)
    assert not (tmp_path / "missing").exists()


def test_nested_reserved_folder(tmp_path):
    with pytest.raises(ValueError, match="development"):
        development_path(tmp_path / "holdout" / "group" / "structures" / "frames.extxyz")


def test_path_boundary(tmp_path):
    root = tmp_path / "trial"
    root.mkdir()
    payload = tmp_path / "file"
    payload.write_text("external")
    (root / "other").symlink_to(tmp_path, target_is_directory=True)
    for name in ("../file", str(payload), "other/file"):
        with pytest.raises(ValueError, match="payload"):
            local_payload(root, name)


def test_generation_name_collision(tmp_path):
    folder = tmp_path / "inputs"
    generation.example(folder)
    path = folder / "generation.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["systems"]["config"] = cfg["systems"].pop("water")
    cfg["generation"].update(attempts=8, keep=2, blocks={"config": [3]})
    path.write_text(yaml.safe_dump(cfg))
    api.generate(path, tmp_path / "out")
    hashes = read(tmp_path / "out/generation.json")["files"]
    assert hashes == {"config": sha256(path), "config/pool": sha256(folder / "seed.extxyz")}
    assert api.verify_generation(tmp_path / "out")["verified"]


def test_unrecognized_example_has_no_side_effects(tmp_path):
    with pytest.raises(ValueError, match="demo"):
        api.initialize(tmp_path / "typo", "demoo")
    assert not (tmp_path / "typo").exists()
