"""Post-fit CPU MgCl2 response comparisons at identical initial states."""

import time

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from ion_fit import restore
from ion_model import Ionic
from mg_response import SPEC, TARGET, correction
from qualify import evaluate
from salt_common import read, sha256, write
from stages_qe import snapshot


def calculate(a, model, n):
    e, f = evaluate(model, a)
    stats = {}
    if n:
        corr, stats = correction(a, n)
        e += corr[0]
        f += corr[1:].reshape(-1, 3)
    if not np.isfinite(e) or not np.isfinite(f).all():
        raise ValueError("Nonfinite result")
    return e, f, stats


def trial(a, fit, steps=100):
    a = a.copy()
    n = fit["iterations"]
    model = restore(fit, Ionic(SPEC))
    d = a.get_all_distances(mic=True)
    i, j = np.unravel_index(
        np.where(a.numbers[:, None] != a.numbers[None, :], d, np.inf).argmin(), d.shape
    )
    u = a.get_distance(i, j, mic=True, vector=True) / d[i, j]
    contact = []
    for r in np.linspace(d[i, j], 1.65, 7):
        b = a.copy()
        b.positions[j] += u * (r - d[i, j])
        e, f, stats = calculate(b, model, n)
        contact.append([float(r), e, float(f[j] @ u), stats.get("max_mu_eA")])
    h = units.fs
    m = a.get_masses()[:, None]
    p = a.get_momenta()
    e, f, _ = calculate(a, model, n)
    e0 = e + 0.5 * (p * p / m).sum()
    drift = []
    times = []
    resp = []
    rmin = np.inf
    for _ in range(steps):
        start = time.perf_counter()
        p += 0.5 * h * f
        a.positions += h * p / m
        e, f, stats = calculate(a, model, n)
        p += 0.5 * h * f
        times.append(time.perf_counter() - start)
        resp.append(stats)
        drift.append(float(1000 * (e + 0.5 * (p * p / m).sum() - e0) / len(a)))
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        rmin = min(float(d.min()), rmin)
        if rmin < 1.4 or abs(drift[-1]) > 2:
            break
    return {
        "contact": contact,
        "min_A": rmin,
        "steps": len(drift),
        "drift_meV_atom": drift,
        "ms_step": float(1000 * np.median(times)),
        "max_residual": max(s.get("residual", 0.0) for s in resp),
        "max_mu": max(s.get("max_mu_eA", 0.0) for s in resp),
        "stable": len(drift) == steps
        and rmin >= 1.4
        and max(map(abs, drift)) <= 2
        and contact[-1][2] > 0,
    }


def run():
    fits = read(TARGET / "freeze.json")["fits"]
    val = read(TARGET / "validation.json")
    a = snapshot("mgcl2", 9500, 11500)
    MaxwellBoltzmannDistribution(a, temperature_K=1150, rng=np.random.default_rng(680))
    Stationary(a)
    result = {}
    for arm, fit in fits.items():
        path = TARGET / f"nve-{arm}.json"
        if not path.exists():
            write(
                path, {"hash": sha256(TARGET / "freeze.json"), "trial": trial(a, fit)}
            )
        saved = read(path)
        if saved["hash"] != sha256(TARGET / "freeze.json"):
            raise ValueError("Changed fit")
        result[arm] = saved["trial"]
    best = min(("formal", "adaptive"), key=lambda k: val[k]["pair_vector_rmse"])
    decisions = {}
    for arm in ("field", "three", "mutual"):
        m = val[arm]
        gain = 1 - m["pair_vector_rmse"] / val[best]["pair_vector_rmse"]
        ratio = result[arm]["ms_step"] / result[best]["ms_step"]
        ok = (
            m["all"]["rmse"] <= 0.1
            and m["energy_meV_atom"] <= 5
            and m["all"]["p95"] <= 0.35
            and m["all"]["max"] <= 0.8
        )
        decisions[arm] = {
            "pair_gain": gain,
            "cpu_time_ratio": ratio,
            "screen": ok
            and gain >= 0.1
            and ratio <= 2
            and result[arm]["stable"]
            and result[best]["stable"],
        }
    write(
        TARGET / "decision.json",
        {
            "control": best,
            "decisions": decisions,
            "scope": "100 step CPU screening only",
        },
    )
    print(decisions)


if __name__ == "__main__":
    run()
