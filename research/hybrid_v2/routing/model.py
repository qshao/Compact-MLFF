"""ASE interface for MgCl2 routing using only current model state and geometry."""

from ase.calculators.calculator import Calculator, all_changes

from compact_mlff.physics import benefit
from compact_mlff.study.storage import read, sha256

from ..adaptive.model import predict


class LearnedHybrid(Calculator):
    """Frozen per-budget fit. All input reference calculators and labels are ignored."""

    kernel_module = benefit
    implemented_properties = ("energy", "forces")

    def __init__(self, path, **kwargs):
        super().__init__(**kwargs)
        bundle = read(path)
        self.fit = bundle["fit"]
        self.reg = bundle["reg"]
        self.route = bundle["route"]
        if (
            self.fit["system"] != "mgcl2"
            or self.fit["mode"] != "formal"
            or not 0 <= self.route["amplitude"] <= 1
            or self.route["budget"] not in (10, 20, 30)
            or sha256(self.kernel_module.__file__) != bundle["kernel"]
        ):
            raise ValueError("Incompatible routing bundle")
        self.gate = None
        self.gain = None

    def correction(self, model, g):
        scores = benefit.predict_gain(benefit.features(model, g), g[2], self.reg)
        self.gain = scores.detach().numpy()
        if self.route["amplitude"] == 0:
            return model.base, scores * 0
        de, gate = benefit.refine(model, scores, self.route)
        return model.base + self.route["amplitude"] * de, gate

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        e, f, self.gate = predict(self.atoms, self.fit, "learned", self.correction)
        self.results = {"energy": e, "forces": f}
