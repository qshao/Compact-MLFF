import numpy as np
import pytest

from transport import compare, correlation, estimate


def test_unbiased():
    x = np.random.default_rng(44).normal(size=(81, 3))
    v = x - x.mean(0)
    expected = [np.mean(v * v)] + [np.mean(v[:-i] * v[i:]) for i in range(1, 11)]
    np.testing.assert_allclose(correlation(x, 10), expected, atol=1e-14)


def test_gate():
    with pytest.raises(ValueError):
        estimate({}, 2, 10)
    rows = []
    for n in (4, 8):
        for seed in (1, 2):
            x = np.zeros((120, n, 3))
            rows.append(
                {
                    "system": "test",
                    "checkpoint": "synthetic",
                    "trajectory_id": (n, seed),
                    "model_confirmed": True,
                    "equilibrated": True,
                    "stress_verified": True,
                    "sampling_verified": True,
                    "unwrapped_com_m": x,
                    "com_velocity_m_s": x,
                    "formal_charge_e": [1, -1] * (n // 2),
                    "mass_kg": np.full(n, 1e-26),
                    "off_diagonal_Pa": np.zeros((120, 3)),
                    "dt_s": 1.0e-15,
                    "temperature_K": 350,
                    "volume_m3": n * 1e-28,
                }
            )
    assert compare(rows, 2, 10)[4]["conductivity_S_m_lag10"]["mean"] == 0
    with pytest.raises(ValueError):
        compare(rows[:2], 2, 10)
    with pytest.raises(ValueError):
        compare(rows + rows[:1], 2, 10)
