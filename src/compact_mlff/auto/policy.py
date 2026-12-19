"""Validate neural search options and partition whole training groups."""

import numpy as np


def settings(options):
    p = dict(
        seeds=[17, 41],
        curation=None,
        compactops=None,
        race=None,
        retries=1,
        physical_penalty=0.0,
        epochs=[2, 5, 12],
        eta=2,
        candidates=6,
        grid={},
        efficiency=False,
        native_teachers=[],
        native_threads=0,
        qualification={},
        max_parameters=1000000,
        checkpoint=4,
        repeats=15,
        attempts=6,
        teacher_weight=0.3,
        spread_limit=0.15,
        distance_limit=0.75,
        energy_scale=0.005,
        force_scale=0.3,
        stress_scale=0.01,
        max_bytes=10000000,
        max_ms=1000.0,
        max_gpu_bytes=4000000000,
        objective="fastest",
        replicas=[1],
        md={},
        compression_tolerance=0.005,
    )
    if not isinstance(options, dict) or set(options) - set(p):
        raise ValueError("Unsupported neural search policy")
    p.update(options)
    if p["compactops"] is not None:
        c = p["compactops"]
        defaults = dict(
            backend="torch", batch_size=8, graph=False, cache_bytes=512 * 1024**2
        )
        if not isinstance(c, dict) or set(c) - set(defaults):
            raise ValueError("Invalid compactops options")
        c = {**defaults, **c}
        if (
            c["backend"] not in ("torch", "cuda", "auto")
            or type(c["graph"]) != bool
            or any(type(c[k]) != int or c[k] < 1 for k in ("batch_size", "cache_bytes"))
        ):
            raise ValueError("Invalid compactops controls")
        p["compactops"] = c
    if (
        p["objective"]
        not in ("fastest", "smallest", "accurate", "balanced", "memory", "utility")
        or type(p["efficiency"]) != bool
        or (p["objective"] == "utility" and not p["efficiency"])
        or not isinstance(p["grid"], dict)
        or not isinstance(p["md"], dict)
        or {"seeds", "attempts"} & set(p["md"])
    ):
        raise ValueError("Invalid search settings")
    for key in ("epochs", "seeds", "replicas"):
        xs = p[key]
        if (
            not isinstance(xs, list)
            or len(xs) != len(set(xs))
            or not xs
            or any(type(x) != int or x <= 0 for x in xs)
        ):
            raise ValueError("Use unique positive integer lists")
    if (
        len(p["seeds"]) < 2
        or len(p["epochs"]) < 2
        or sorted(p["epochs"]) != p["epochs"]
        or p["replicas"][0] != 1
    ):
        raise ValueError("Require two seeds, increasing rungs and original size")
    for key in (
        "eta",
        "candidates",
        "checkpoint",
        "repeats",
        "attempts",
        "max_bytes",
        "max_gpu_bytes",
    ):
        if type(p[key]) != int or p[key] < 1:
            raise ValueError("Invalid integer limit")
    if (
        p["eta"] < 2
        or p["candidates"] < (4 if p["efficiency"] else 3)
        or p["repeats"] < 3
        or p["teacher_weight"] > 1
    ):
        raise ValueError(
            "Require multiple families, repetitions and bounded teacher influence"
        )
    for key in (
        "max_ms",
        "spread_limit",
        "distance_limit",
        "energy_scale",
        "force_scale",
        "stress_scale",
        "teacher_weight",
        "compression_tolerance",
    ):
        if type(p[key]) not in (int, float) or not 0 < p[key] < np.inf:
            raise ValueError("Use positive finite thresholds")
    if not isinstance(p["native_teachers"], list) or len(
        set(p["native_teachers"])
    ) != len(p["native_teachers"]):
        raise ValueError("Specify unique native teacher names")
    if (
        type(p["retries"]) != int
        or not 0 <= p["retries"] <= 3
        or type(p["physical_penalty"]) not in (int, float)
        or not 0 <= p["physical_penalty"] < np.inf
    ):
        raise ValueError("Invalid retry budget or physical penalty")
    if p["curation"] is not None:
        from ..portfolio.coverage import options as curate

        p["curation"] = curate(p["curation"])
    q = p["qualification"]
    if not isinstance(q, dict) or (
        q
        and (
            set(q) != {"min_groups", "min_md_fs", "require_checks"}
            or type(q["min_groups"]) != int
            or q["min_groups"] < 1
            or type(q["min_md_fs"]) not in (int, float)
            or not 0 < q["min_md_fs"] < np.inf
            or not isinstance(q["require_checks"], list)
            or not q["require_checks"]
            or not all(isinstance(k, str) for k in q["require_checks"])
        )
    ):
        raise ValueError(
            "Predeclare qualification groups, MD duration and application checks"
        )
    if type(p["native_threads"]) != int or not 0 <= p["native_threads"] <= 256:
        raise ValueError("Invalid native thread count")
    if type(p["max_parameters"]) != int or p["max_parameters"] < 1:
        raise ValueError("Specify a parameter limit")
    return p


def split(pool, seed):
    groups = sorted({f.parent for f in pool})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    hold = set(groups[: max(1, len(groups) // 4)])
    return [f for f in pool if f.parent not in hold], [
        f for f in pool if f.parent in hold
    ]
