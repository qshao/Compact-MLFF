"""Read a trusted study bundle under the corresponding device lease."""

from contextlib import contextmanager
from pathlib import Path

from ase.calculators.calculator import all_changes

from .bundle import device
from .calculator import StateCalculator
from .chemistry import compatible
from .models import calculator, predict
from .storage import verify


class BundleCalculator(StateCalculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, passport, engine):
        super().__init__()
        self.passport = passport
        self.engine = engine
        if passport["model"]["family"] in ("science", "auto"):
            self.implemented_properties = list(engine.implemented_properties)

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        if self.engine is None:
            raise RuntimeError("Bundle context closed")
        if not compatible(atoms, self.passport["domain"]):
            raise ValueError("Supply a geometry in the model domain")
        energy, forces = predict(self.engine, atoms)
        self.results = dict(energy=energy, forces=forces)
        for key in ("stress", "dipole"):
            if key in self.implemented_properties:
                self.results[key] = self.engine.get_property(key, atoms)


@contextmanager
def open_model(bundle, gpu=None):
    """Yield an ASE calculator for local trusted files. Keep simulations inside the context."""
    bundle = Path(bundle).resolve()
    passport = verify(bundle)
    meta = passport["model"]
    if meta["family"] != "auto" and (
        meta["family"] in ("pair", "network", "science")
    ) != (gpu is None):
        raise ValueError("Specify --gpu for native neural models only")
    with device(gpu):
        if meta["family"] == "auto":
            from ..auto.neural import NeuralCalculator
            from .storage import read

            engine = NeuralCalculator(
                read(bundle / meta["file"], meta["sha256"]),
                "cpu" if gpu is None else "cuda",
            )
        else:
            engine = calculator(bundle / meta["file"], meta)
        calc = BundleCalculator(passport, engine)
        try:
            yield calc
        finally:
            calc.engine = None
            calc.reset()
