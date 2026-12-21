"""Post-qualification transport analysis in SI. Never infer eligibility from timing runs."""

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.fft import irfft, next_fast_len, rfft


def correlation(x, stop):
    """Unbiased component-averaged autocorrelation on the first axis."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 3 or not 1 <= stop < len(x):
        raise ValueError("Invalid lag")
    n = len(x)
    y = rfft(x - x.mean(0), n=next_fast_len(2 * n), axis=0)
    s = irfft((y * y.conj()).real, n=next_fast_len(2 * n), axis=0)[: stop + 1]
    return s.mean(1) / (n - np.arange(stop + 1))


def estimate(record, lo, hi):
    """One independent equilibrium run, unwrapped whole-ion centers and full stress."""
    if not all(
        record.get(k) is True
        for k in (
            "model_confirmed",
            "equilibrated",
            "stress_verified",
            "sampling_verified",
        )
    ):
        raise ValueError(
            "Missing independent model, equilibrium, stress or sampling evidence"
        )
    x = np.asarray(record["unwrapped_com_m"], float)
    v = np.asarray(record["com_velocity_m_s"], float)
    q = np.asarray(record["formal_charge_e"], float)
    m = np.asarray(record["mass_kg"], float)
    pressure = np.asarray(record["off_diagonal_Pa"], float)
    dt, T, V = (float(record[k]) for k in ("dt_s", "temperature_K", "volume_m3"))
    if (
        x.shape != v.shape
        or x.shape != (len(x), len(q), 3)
        or m.shape != q.shape
        or pressure.shape != (len(x), 3)
        or abs(q.sum()) > 1e-10
        or not np.any(q > 0)
        or not np.all(m > 0)
        or min(dt, T, V) <= 0
        or not 1 <= lo < hi <= len(x) // 10
    ):
        raise ValueError("Invalid transport arrays or lag window")
    if not all(np.isfinite(t).all() for t in (x, v, m, q, pressure, [dt, T, V])):
        raise ValueError("Nonfinite values")
    x = x - np.average(x, axis=1, weights=m)[:, None, :]
    J = elementary_charge * np.einsum("tij,i->tj", v, q)
    current = correlation(J, hi)
    stress = correlation(pressure, hi)
    result = {}
    for i in (lo, hi):
        result[f"conductivity_S_m_lag{i}"] = float(
            np.trapz(current[: i + 1], dx=dt) / (V * Boltzmann * T)
        )
        result[f"viscosity_Pa_s_lag{i}"] = float(
            np.trapz(stress[: i + 1], dx=dt) * V / (Boltzmann * T)
        )
    lags = np.unique(np.linspace(lo, hi, 20, dtype=int))
    for charge in sorted(set(q)):
        pos = x[:, q == charge]
        msd = [np.mean(np.sum((pos[k:] - pos[:-k]) ** 2, axis=2)) for k in lags]
        result[f"D_q{charge:+g}_m2_s"] = float(np.polyfit(lags * dt, msd, 1)[0] / 6)
    return result


def compare(records, lo, hi):
    """Report independent-start standard errors by size. Check lag plateaus separately."""
    if len({r["trajectory_id"] for r in records}) != len(records):
        raise ValueError("Reused run")
    groups = {}
    state = None
    for r in records:
        size = len(r["formal_charge_e"])
        charges, freq = np.unique(r["formal_charge_e"], return_counts=True)
        key = (
            r["system"],
            r["checkpoint"],
            r["temperature_K"],
            r["dt_s"],
            tuple(charges),
            tuple(freq / size),
        )
        if state is None:
            state = key
            volume = r["volume_m3"] / size
        if key != state or not np.isclose(
            r["volume_m3"] / size, volume, rtol=1e-5, atol=0
        ):
            raise ValueError("Changed conditions")
        groups.setdefault(size, []).append(estimate(r, lo, hi))
    if len(groups) < 2 or min(map(len, groups.values())) < 2:
        raise ValueError("Need replicated system sizes")
    out = {}
    for size, values in groups.items():
        out[size] = {}
        for k in values[0]:
            y = [v[k] for v in values]
            out[size][k] = {
                "mean": float(np.mean(y)),
                "sem": float(np.std(y, ddof=1) / np.sqrt(len(y))),
                "runs": len(y),
            }
    return out
