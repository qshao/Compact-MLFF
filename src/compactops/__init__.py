"""CompactOps fixed-geometry training and inference primitives."""

from .geometry import Batch, periodic_edges
from .operators import evaluate, prepare

__all__ = ["Batch", "evaluate", "periodic_edges", "prepare"]
