"""Mg-centered learned response calculator. Inference never needs reference labels."""

from compact_mlff.physics import benefit
from compact_mlff.physics import neighborhood as nb
from compact_mlff.study.storage import read, sha256

from ..routing.model import LearnedHybrid


class NeighborhoodHybrid(LearnedHybrid):
    kernel_module = nb

    def __init__(self, path, **kwargs):
        super().__init__(path, **kwargs)
        if read(path)["features"] != sha256(benefit.__file__):
            raise ValueError("Changed descriptor implementation")
        self.centers = None

    def correction(self, model, g):
        centers, shell, _ = nb.shells(g)
        scores = nb.center_scores(
            nb.descriptors(benefit.features(model, g), centers, shell), self.reg
        )
        self.centers = centers.detach().numpy()
        self.gain = scores.detach().numpy()
        gate = nb.shared_gate(shell, scores, self.route)
        if self.route["amplitude"] == 0:
            return model.base, gate * 0
        return model.base + self.route["amplitude"] * nb.correction(model, gate), gate
