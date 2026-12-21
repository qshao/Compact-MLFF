from collections import Counter

from .report import summary
from .threads import CASES, delta, schedule


def test_design():
    jobs = list(schedule())
    assert len(set(jobs)) == len(jobs) == 96
    for key in CASES:
        for rep in range(3):
            assert sorted(t for k, r, t in jobs if k == key and r == rep) == [
                1,
                2,
                4,
                8,
            ]
    for salt in ("nacl", "mgcl2"):
        group = [t for k, r, t in jobs if k.startswith(salt)]
        for pos in range(4):
            assert set(Counter(group[pos::4]).values()) == {3}


def test_parity():
    ref = {"energy": -9.0, "forces": [[0.0, 0.0, 0.0]] * 20}
    assert delta(ref, ref)["pass"]
    assert not delta({**ref, "energy": -8.99}, ref)["pass"]
    assert not delta({**ref, "forces": [[0.006, 0.0, 0.0]] + ref["forces"][1:]}, ref)[
        "pass"
    ]


def test_gate():
    r = {
        "speedup": 2.0,
        "pass": True,
        "memory": 10.0,
        "control": 2.0,
        "elapsed": 1.0,
        "extra_attempts": 0,
    }
    assert not summary([r] * 11)["eligible_for_confirmation"]
    assert summary([r] * 12)["eligible_for_confirmation"]
    assert not summary([r] * 11 + [{**r, "pass": False}])["eligible_for_confirmation"]
