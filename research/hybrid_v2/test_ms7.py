import pytest
from ase import Atoms

from .ms7 import environment, sha256, verify, write


def test_contact():
    a = Atoms(
        "Na2Cl2",
        positions=[[0, 0, 0], [4, 0, 0], [8, 0, 0], [5, 0, 0]],
        cell=[10] * 3,
        pbc=True,
    )
    r = environment(a, [1, 0, 0, 0])
    assert r["nearest_like"] == 4 and r["nearest_unlike"] == pytest.approx(2)
    assert r["coordination"] == 1


def test_gate(tmp_path):
    root = tmp_path
    write(root / "plan.json", {"options": {"control": {}, "a": {}}})
    plan = sha256(root / "plan.json")
    write(root / "staged.json", {"plan": plan})
    for stage in ("screen", "challenge", "confirmation"):
        folder = root / stage
        write(
            folder / "report.json",
            {
                "plan": plan,
                "summary": {
                    s: {"a": {"runs": 6 if stage == "confirmation" else 1}}
                    for s in ("nacl", "mgcl2")
                },
            },
        )
        write(
            folder / "selection.json",
            {
                "policy": sha256(root / "staged.json"),
                "report": sha256(folder / "report.json"),
                "candidates": {s: ["a"] for s in ("nacl", "mgcl2")},
            },
        )
    assert verify(root) == sha256(root / "confirmation/report.json")
    write(
        root / "confirmation/report.json", {"plan": plan, "summary": {}}, replace=True
    )
    with pytest.raises(ValueError):
        verify(root)
