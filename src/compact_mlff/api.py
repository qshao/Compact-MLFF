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
from .uncertainty.replay import revise
from .uncertainty.report import verify_revision
from .uncertainty.risk import RiskModel, reliability

from .portable.ingest import ingest, dataset
from .portable.preflight import preflight
from .portable.registry import promote, rollback, predict
from .portable.checks import validate as application_checks
from .portable.adapters import catalog

from .science.workflow import campaign, verify_campaign

from .auto.workflow import automate, verify_auto
from .auto.retime import retime
from .auto.qualification import qualify

__all__ = [
    "automate",
    "verify_auto",
    "retime",
    "qualify",
    "campaign",
    "verify_campaign",
    "ingest",
    "dataset",
    "preflight",
    "promote",
    "rollback",
    "predict",
    "application_checks",
    "catalog",
    "revise",
    "verify_revision",
    "RiskModel",
    "reliability",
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
