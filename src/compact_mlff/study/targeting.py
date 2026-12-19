"""Use distances to development probes to learn an operation and intensity policy."""

import numpy as np
from scipy.spatial import cKDTree


class Targeting:
    def __init__(self, known, probes, radius, spec, previous):
        self.radius = radius
        self.options = [(op, mode) for op in spec["operations"] for mode in spec["modes"]]
        self.probes = np.vstack([f.x for f in probes])
        self.before = cKDTree(np.vstack([f.x for f in known])).query(self.probes)[0]
        self.missing = self.before > radius
        self.stats = {op + "/" + mode: [0, 0.0] for op, mode in self.options}
        old = (previous or {}).get("targeting", {}).get("yield_by_action", {})
        gains = np.array([old.get(key, 0.0) for key in self.stats])
        # Allocate at least a quarter of the effort uniformly for exploration.
        self.prob = np.ones(len(gains)) / len(gains)
        if gains.sum() > 0:
            self.prob = 0.25 * self.prob + 0.75 * gains / gains.sum()
        self.cum = self.prob.cumsum()
        self.cum[-1] = 1.0

    def action(self, x):
        op, mode = self.options[np.searchsorted(self.cum, x)]
        self.stats[op + "/" + mode][0] += 1
        return op, mode

    def gain(self, frame, row):
        after = cKDTree(frame.x).query(self.probes)[0]
        reduction = np.maximum(0, self.before - after) / np.maximum(self.before, self.radius)
        gain = float(np.mean(reduction[self.missing])) if self.missing.any() else 0.0
        row["target_gain"] = gain
        row["weight"] *= 1 + 10 * gain
        self.stats[row["operation"] + "/" + row["mode"]][1] += gain / row["estimated_cost"]

    def report(self, chosen):
        after = self.before
        if chosen:
            after = np.minimum(
                after, cKDTree(np.vstack([f.x for f, row in chosen])).query(self.probes)[0]
            )
        return dict(
            uncovered_before=int(self.missing.sum()),
            uncovered_with_shortlist=int((after > self.radius).sum()),
            probe_environments=len(after),
            probabilities=dict(zip(self.stats, self.prob.tolist(), strict=True)),
            yield_by_action={k: total / max(n, 1) for k, (n, total) in self.stats.items()},
        )
