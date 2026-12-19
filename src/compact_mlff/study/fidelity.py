"""Training-only discrepancy model, transfer checks and explicit high-level escalation."""

import numpy as np
from scipy.spatial import cKDTree

from . import network
from .chemistry import compositions, vocabulary
from .control import cost
from .models import predict


class Router:
    def __init__(self, cfg, ledger, anchors):
        self.cfg, self.ledger = cfg, ledger
        self.low = cfg["fidelity"]["low"]
        self.high = cfg["target"]
        self.spec = cfg["fidelity"]
        self.n0 = len(anchors)
        self.pairs = list(anchors)
        self.records = {}
        self.events = []
        self.safe = True
        self.train_delta(anchors)

    def correction(self, frames):
        differences = {}
        for f in frames:
            h = self.ledger.get(f, self.high)
            l = self.ledger.get(f, self.low)
            differences[f.id] = dict(
                energy=h["energy"] - l["energy"], forces=np.subtract(h["forces"], l["forces"])
            )
        return network.train(
            frames,
            differences,
            dict(width=self.spec.get("width", 12), depth=1, radial=5, angular=True),
            self.cfg["seed"],
            self.cfg["cutoff"],
        )

    def errors(self, f, calc):
        e, forces = predict(calc, f.atoms)
        h = self.ledger.get(f, self.high)
        l = self.ledger.get(f, self.low)
        delta = 1000 * (forces + l["forces"] - h["forces"])
        errors = dict(
            energy_meV_atom=1000 * abs(e + l["energy"] - h["energy"]) / len(f.atoms),
            force_meV_A=float(np.sqrt(np.mean(delta**2))),
            worst_meV_A=float(np.max(abs(delta))),
        )
        a = self.cfg["accuracy"]
        return dict(
            id=f.id,
            errors=errors,
            passed=all(v <= a[k] * a["method_fraction"] for k, v in errors.items()),
        )

    def train_delta(self, anchors):
        # Reserve one calibration point per system for transfer checks.
        hold = [next(f for f in reversed(anchors) if f.system == s) for s in self.cfg["systems"]]
        fit = [f for f in anchors if f not in hold]
        species = vocabulary(anchors)
        if np.linalg.matrix_rank(compositions(fit, species)) < np.linalg.matrix_rank(
            compositions(anchors, species)
        ):
            self.safe = False
            self.events.append(dict(reason="insufficient_composition_rank", passed=False))
        else:
            probe = network.NetworkCalculator(self.correction(fit))
            self.events = [self.errors(f, probe) for f in hold]
            self.safe = all(r["passed"] for r in self.events)
        self.update()

    def update(self):
        self.model = self.correction(self.pairs)
        self.calc = network.NetworkCalculator(self.model)
        self.tree = cKDTree(np.vstack([f.x for f in self.pairs]))

    def route(self, f, offset):
        risk = float(self.tree.query(f.x)[0].max())
        probe = (len(self.records) + offset + 1) % self.spec["audit_every"] == 0
        if not self.safe:
            reason = "transfer_failed"
        elif cost(self.cfg, f, self.low) >= cost(self.cfg, f, self.high):
            reason = "reference_cost"
        elif probe:
            reason = "audit"
        elif risk > self.spec["radius"]:
            reason = "uncovered"
        else:
            reason = "corrected"
        return dict(
            method=self.low if reason == "corrected" else self.high,
            reason=reason,
            paired=reason == "audit",
            distance=risk,
        )

    def apply(self, f, route):
        point = self.ledger.get(f, route["method"])
        if route.get("paired"):
            self.ledger.get(f, self.low)
            audit = self.errors(f, self.calc)
            self.events.append(audit)
            self.pairs.append(f)
            self.safe = self.safe and audit["passed"]
            self.update()
        self.records[f.id] = dict(route, raw=point)

    def snapshot(self, training):
        labels = {}
        source = {}
        for f in training:
            item = self.records.get(f.id)
            if item is None:
                labels[f.id] = self.ledger.get(f, self.high)
                source[f.id] = dict(method=self.high, reason="anchor")
            else:
                source[f.id] = {k: v for k, v in item.items() if k != "raw"}
                if item["method"] == self.low:
                    if not self.safe:
                        source[f.id]["excluded"] = True
                        continue
                    e, force = predict(self.calc, f.atoms)
                    labels[f.id] = dict(
                        energy=item["raw"]["energy"] + e,
                        forces=(force + item["raw"]["forces"]).tolist(),
                    )
                else:
                    labels[f.id] = item["raw"]
        return labels, dict(
            safe=self.safe,
            sources=source,
            checks=list(self.events),
            correction=self.model,
            pairs=[f.id for f in self.pairs],
        )
