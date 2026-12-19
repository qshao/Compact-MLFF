"""Block confidence intervals and explicit insufficient-sampling outcomes."""

import numpy as np
from scipy.stats import t


def estimate(samples, half_width, minimum=8):
    x = np.asarray(samples, float)
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or not 0 < half_width < np.inf
        or type(minimum) != int
        or minimum < 8
    ):
        raise ValueError("Invalid series or precision target")
    y = x - x.mean()
    n = len(x)
    result = dict(
        n=n,
        mean=float(x.mean()),
        converged=False,
        reason="insufficient_variation_or_length",
    )
    if n < minimum * 2 or np.ptp(x) == 0:
        return result
    power = abs(np.fft.rfft(y, 2 * n)) ** 2
    ac = np.fft.irfft(power, 2 * n)[:n]
    ac /= ac[0]
    tau = 1.0
    for i in range(1, n - 1, 2):
        pair = ac[i] + ac[i + 1]
        if pair <= 0:
            break
        tau += 2 * pair
    length = max(2, int(np.ceil(2 * tau)))
    blocks = n // length
    result.update(effective_samples=float(n / tau), block_size=length, blocks=blocks)
    if blocks < minimum:
        result["reason"] = "too_few_blocks"
        return result
    means = x[-blocks * length :].reshape(blocks, length).mean(1)
    width = float(t.ppf(0.975, blocks - 1) * means.std(ddof=1) / np.sqrt(blocks))
    delta = float(abs(means[: blocks // 2].mean() - means[blocks // 2 :].mean()))
    ok = 0 < width <= half_width and delta <= 2 * width
    result.update(
        mean=float(means.mean()),
        half_width_95=width,
        split_difference=delta,
        converged=ok,
        reason="precision_met" if ok else "drift_or_imprecision",
    )
    return result
