"""Fit, profile and bind candidate assessments to the current training set."""

from compact_mlff.data.split import sha256

from . import models
from .storage import local_payload, read, write


def assess_candidates(folder, cfg, active, labels, validation, reference, provenance, i, scorer):
    candidates = []
    for name, spec in cfg["models"].items():
        trial = folder / name
        meta = models.train(trial, cfg, spec, active, labels, validation, reference, provenance)
        path = trial / "assessment.json"
        if not path.exists():
            calc = models.calculator(local_payload(trial, meta["file"]), meta)
            assessment = models.evaluate(calc, validation, reference, cfg["accuracy"])
            if "search" in cfg:
                from .search import profile

                stats = profile(calc, validation, cfg["search"], meta["bytes"])
                assessment["profile"] = stats
                assessment["passed"] = assessment["passed"] and not stats["rejected"]
            if scorer and assessment["passed"]:
                assessment["plugin_score"] = scorer(
                    name, dict(assessment, iteration=i, bytes=meta["bytes"], architecture=spec)
                )
            write(
                path,
                dict(
                    assessment,
                    iteration=i,
                    name=name,
                    sha256=meta["sha256"],
                    bytes=meta["bytes"],
                    dataset=sha256(folder / "dataset.json"),
                ),
            )
        result = read(path)
        if (
            result["dataset"] != sha256(folder / "dataset.json")
            or result["sha256"] != meta["sha256"]
            or result["bytes"] != meta["bytes"]
            or result["iteration"] != i
            or result["name"] != name
        ):
            raise ValueError("Evaluation binding changed")
        candidates.append(result)
    return candidates
