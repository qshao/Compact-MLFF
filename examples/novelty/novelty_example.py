"""An illustrative ranking policy for development frames."""

from compact_mlff.api import Candidate


def score(candidate: Candidate) -> float:
    m = candidate.metrics
    return m["default_score"] + candidate.options.get("bonus", 1.0) * m["novel_fraction"]
