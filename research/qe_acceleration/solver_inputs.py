"""P2/P3 workload and strict input transformations for the original P1 binary."""

from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from ase import Atoms
from ase.io.espresso import read_fortran_namelist
from compact_mlff_engines.periodic import prepare_qe

from .threads import BINARY, CASES, HERE, TRAIN, read, sha256, sources
from .threads import OUT as P1

OUT = P1.parent / "gpu-io-001"
EXTRA = (
    "nacl-7604-12500-original",
    "nacl-7605-12500-original",
    "mgcl2-9203-12500-original",
    "mgcl2-9204-12500-original",
)
P2 = {
    "beta50": {"mixing_beta": 0.50},
    "beta85": {"mixing_beta": 0.85},
    "history12": {"mixing_ndim": 12},
    "tf": {"mixing_mode": "TF"},
}
P3 = {"david4": {"diago_david_ndim": 4}, "rmm": {"diagonalization": "rmm-davidson"}}
IO = {name: {"disk_io": name} for name in ("minimal", "nowf")}
OPTIONS = {"control": {}, **P2, **P3, **IO}


def settings(arm):
    if arm in OPTIONS:
        return OPTIONS[arm].copy()
    parts = arm.split("+")
    ordered = [name for family in (P2, P3, IO) for name in family if name in parts]
    if ordered != parts or any(
        len(set(family).intersection(parts)) > 1 for family in (P2, P3, IO)
    ):
        raise ValueError("Unsupported setting")
    return {k: v for name in parts for k, v in OPTIONS[name].items()}


def render(raw, arm):
    marker = "&ELECTRONS\n"
    original, cards = read_fortran_namelist(StringIO(raw))
    if raw.count(marker) != 1 or dict(original["electrons"]) != {"conv_thr": 1e-10}:
        raise ValueError("Unexpected reference settings")
    result = raw
    for k, v in settings(arm).items():
        section = "control" if k == "disk_io" else "electrons"
        header = "&" + section.upper() + "\n"
        if raw.count(header) != 1 or k in original[section]:
            raise ValueError("Unexpected reference settings")
        result = result.replace(header, header + f"   {k} = {v!r}\n")
        original[section][k] = v
    actual, after = read_fortran_namelist(StringIO(result))
    if actual != original or after != cards:
        raise ValueError("Unintended input change")
    return result


def cases():
    data = sources()
    for key in EXTRA:
        root = TRAIN / "qe" / key
        receipt = read(TRAIN / "done" / f"{key}.json")
        ident = read(root / "identity.json", receipt["identity"])
        original = read(root / "result.json", receipt["result"])
        salt = key.split("-")[0]
        cfg = next(data[k][1] for k in CASES if k.startswith(salt + "-"))
        if (
            ident["binary"] != BINARY
            or ident["image"] != cfg["image"]
            or ident["upfs"]
            != {s: sha256(p) for s, p in cfg["pseudopotentials"].items()}
        ):
            raise ValueError("Changed reference")
        atom = Atoms(
            numbers=ident["numbers"],
            positions=ident["positions"],
            cell=ident["cell"],
            pbc=True,
        )
        (pw,) = [p for p in original["files"] if p.endswith("/pw.in")]
        data[key] = atom, cfg, {"input": original["files"][pw], "receipt": receipt}
    for a, cfg, meta in data.values():
        with TemporaryDirectory() as tmp:
            prepare_qe(a, Path(tmp), cfg)
            pw = Path(tmp) / "pw.in"
            if sha256(pw) != meta["input"]:
                raise ValueError("Changed initial geometry or QE input")
            for name in [*OPTIONS, *(f"{x}+{y}" for x in P2 for y in P3)]:
                render(pw.read_text(), name)
    return data


def plan(data):
    p1 = read(P1 / "plan.json")
    if p1["threads_source"] != sha256(HERE / "threads.py") or any(
        data[k][2] != p1["sources"][k] for k in CASES
    ):
        raise ValueError("Baseline changed")
    return {
        "p1": sha256(P1 / "plan.json"),
        "device": p1["device"],
        "binary": BINARY,
        "threads": 2,
        "sources": {k: v[2] for k, v in data.items()},
        "cases": list(CASES),
        "confirmation": list(EXTRA),
        "options": OPTIONS,
        "code": {
            k: sha256(HERE / k)
            for k in ("solver_inputs.py", "solvers.py", "solver_run.py")
        },
    }


if __name__ == "__main__":
    print("Verified inputs:", list(cases()))
