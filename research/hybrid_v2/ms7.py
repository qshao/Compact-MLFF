"""Replay training-only whole-melt errors after the staged QE study."""

import subprocess
import time

import numpy as np

from compact_mlff.study.storage import read, sha256, write

from .curve_data import OUT, arrays, train
from .curve_fit import targets
from .selection_audit import BASES, DEST, equations, gram, score, solution

QE = OUT.parents[1] / "qe_acceleration/gpu-io-001"
MS7 = OUT.parent / "ms7-001"


def verify(root):
    plan = sha256(root / "plan.json")
    policy = sha256(root / "staged.json")
    if read(root / "staged.json")["plan"] != plan:
        raise ValueError("Wrong plan")
    selected = None
    for stage in ("screen", "challenge", "confirmation"):
        folder = root / stage
        report = read(folder / "report.json")
        if report["plan"] != plan or set(report["summary"]) != {"nacl", "mgcl2"}:
            raise ValueError("Incomplete QE report")
        for salt, stats in report["summary"].items():
            expected = (
                selected[salt]
                if selected is not None
                else set(read(root / "plan.json")["options"]) - {"control"}
            )
            if set(expected) != set(stats) or any(
                v["runs"] != (6 if stage == "confirmation" else 1)
                for v in stats.values()
            ):
                raise ValueError("Missing QE trials")
        if stage != "confirmation":
            choice = read(folder / "selection.json")
            if choice["policy"] != policy or choice["report"] != sha256(
                folder / "report.json"
            ):
                raise ValueError("QE selection mismatch")
            selected = choice["candidates"]
    return sha256(root / "confirmation/report.json")


def wait():
    print("Waiting for successful qe-staged-gpu1 exit", flush=True)
    while True:
        lines = subprocess.check_output(
            [
                "systemctl",
                "--user",
                "show",
                "qe-staged-gpu1",
                "-p",
                "SubState",
                "-p",
                "Result",
                "-p",
                "ExecMainStatus",
            ],
            text=True,
        )
        state = dict(s.split("=", 1) for s in lines.splitlines())
        if (
            state["SubState"] == "exited"
            and state["Result"] == "success"
            and state["ExecMainStatus"] == "0"
        ):
            return verify(QE)
        if state["SubState"] in {"failed", "dead", "exited"}:
            raise RuntimeError(state)
        time.sleep(180)


def environment(a, errors):
    atom = int(np.argmax(errors))
    distances = a.get_distances(atom, range(len(a)), mic=True)
    unlike = a.numbers != a.numbers[atom]
    like = ~unlike
    like[atom] = False
    cutoff = 3.5 if 11 in a.numbers else 3.15
    return {
        "atom": atom,
        "species": a[atom].symbol,
        "nearest_like": float(distances[like].min()),
        "nearest_unlike": float(distances[unlike].min()),
        "coordination": int(np.sum(distances[unlike] < cutoff)),
    }


def replay(name, receipt):
    source = DEST / f"{name}.json"
    audit = read(source)
    data = train(name)
    D, Y = arrays(name, data)
    X = D[:, :, :702]
    y = targets(D, Y)["local" if name == "nacl" else "three"]
    groups = np.array([int(a.info["group_id"]) for a in data])
    if set(map(int, audit["melts"])) != set(groups) or len(data) != 256:
        raise ValueError("Incomplete training archive")
    rows = []
    for seed, m in audit["melts"].items():
        idx = np.flatnonzero(groups != int(seed))
        test = np.flatnonzero(groups == int(seed))
        fit = m["results"]["all"]
        if idx.tolist() != fit["indices"] or test.tolist() != m["test"]:
            raise ValueError("Changed fold")
        eq = equations(X, y, idx, *gram(X, y, idx))
        for k in BASES:
            ref = fit["scores"][str(k)]
            w, offset = solution(eq, k, ref["ridge"])
            d = X[test, :, :k] @ w - y[test]
            d[:, 0] += offset
            for metric, value in score(d).items():
                np.testing.assert_allclose(
                    value, ref["all"][metric], rtol=1e-5, atol=1e-7
                )
            for i, err in zip(test, d, strict=True):
                a = data[i]
                v = np.linalg.norm(err[1:].reshape(-1, 3), axis=1)
                rows.append(
                    {
                        "id": a.info["config_id"],
                        "melt": seed,
                        "variant": a.info["variant"],
                        "basis": k,
                        **score(err[None, :]),
                        "p75": float(np.percentile(v, 75)),
                        "p99": float(np.percentile(v, 99)),
                        "above_0.8": int(np.sum(v > 0.8)),
                        **environment(a, v),
                    }
                )
    write(
        MS7 / f"{name}.json",
        {
            "qe_report": receipt,
            "source": sha256(source),
            "code": sha256(__file__),
            "rows": rows,
        },
    )
    print(name, len(rows), "frame and basis records verified", flush=True)


if __name__ == "__main__":
    receipt = wait()
    for name in ("nacl", "mgcl2"):
        replay(name, receipt)
    write(
        MS7 / "complete.json", {s: sha256(MS7 / f"{s}.json") for s in ("nacl", "mgcl2")}
    )
