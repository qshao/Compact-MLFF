"""Read a trusted study bundle under the corresponding device lease."""

from contextlib import contextmanager
from pathlib import Path

from ase.calculators.calculator import Calculator, all_changes

from .bundle import device
from .chemistry import compatible
from .models import calculator, predict
from .storage import verify


class BundleCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, passport, engine):
        super().__init__()
        self.passport = passport
        self.engine = engine

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self.engine is None:
            raise RuntimeError("Bundle context closed")
        if not compatible(atoms, self.passport["domain"]):
            raise ValueError("Supply a geometry in the model domain")
        energy, forces = predict(self.engine, atoms)
        self.results = dict(energy=energy, forces=forces)


@contextmanager
def open_model(bundle, gpu=None):
    """Yield an ASE calculator for local trusted files. Keep simulations inside the context."""
    bundle = Path(bundle).resolve()
    passport = verify(bundle)
    meta = passport["model"]
    if (meta["family"] in ("pair", "network")) != (gpu is None):
        raise ValueError("Specify --gpu for native neural models only")
    with device(gpu):
        calc = BundleCalculator(passport, calculator(bundle / meta["file"], meta))
        try:
            yield calc
        finally:
            calc.engine = None
            calc.reset()
