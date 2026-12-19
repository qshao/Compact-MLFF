"""Public Python entry points for studies. Use pathlib.Path for filesystem arguments."""

from .plugins import Candidate, Scorer, discover
from .study.benchmark import benchmark
from .study.deploy import open_model
from .study.evidence import confirm
from .study.examples import initialize
from .study.generation import generate, verify_generation
from .study.inputs import load_inputs
from .study.report import audit
from .study.run import run

__all__ = [
    "Candidate",
    "Scorer",
    "audit",
    "benchmark",
    "confirm",
    "discover",
    "generate",
    "initialize",
    "load_inputs",
    "open_model",
    "run",
    "verify_generation",
]
