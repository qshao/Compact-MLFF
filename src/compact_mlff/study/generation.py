"""Low-cost system design and iterative shortlisting from development pool seeds."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import iread
from ase.io import write as export
from scipy.stats import qmc

from compact_mlff.data.split import sha256
from compact_mlff.physics.cache import structure_hash

from .chemistry import domain, geometry_key
from .design import descriptor
from .geometry import OPERATIONS, Reject, blocks, build, screen, topology
from .inputs import Frame, development_path
from .schema import fields, name_ok, number, read_config
from .shortlist import shortlist
from .storage import inventory, write

MODES = ["explore", "exploit", "stress"]


def policy(cfg):
    settings = cfg["generation"]
    defaults = dict(
        operations=sorted(OPERATIONS),
        modes=MODES,
        spacing_A=3.3,
        gap_A=10.0,
        min_contact_A=1.0,
        contacts_A={},
        sizes=[],
        size_exponent=1.0,
        balance=True,
        adaptive=False,
    )
    fields(settings, ["attempts", "keep", "blocks"], defaults)
    p = {**defaults, **settings}
    if "methods" in cfg and "size_exponent" in settings:
        raise ValueError("For a full study set size_exponent on each method")
    fields(p["blocks"], cfg["systems"])
    if type(p["balance"]) is not bool or type(p["adaptive"]) is not bool:
        raise ValueError("balance must be boolean")
    for k in ("attempts", "keep"):
        number(p[k], k, True)
    if p["keep"] > p["attempts"]:
        raise ValueError("keep exceeds generation attempts")
    for k in ("spacing_A", "gap_A", "min_contact_A", "size_exponent"):
        number(p[k], k)
    if p["size_exponent"] > 4:
        raise ValueError("Use size_exponent up to 4")
    for k, allowed in (("operations", OPERATIONS), ("modes", MODES)):
        items = p[k]
        if (
            not isinstance(items, list)
            or not items
            or set(items) - set(allowed)
            or len(items) != len(set(items))
        ):
            raise ValueError(f"Supply a nonempty list of unique {k} from {sorted(allowed)}")
    if not isinstance(p["contacts_A"], dict):
        raise ValueError("Expected a mapping of element pairs to minimum contacts")
    for pair, limit in p["contacts_A"].items():
        if (
            not isinstance(pair, str)
            or len(pair.split("-")) != 2
            or any(s not in atomic_numbers for s in pair.split("-"))
        ):
            raise ValueError("Expected element pairs such as O-H")
        number(limit, pair)
    for group in [*p["blocks"].values(), p["sizes"]]:
        if not isinstance(group, list):
            raise ValueError("Expected lists of block lengths and molecule counts")
        for n in group:
            number(n, "molecule or atom count", True)
    if not all(p["blocks"].values()):
        raise ValueError("Supply molecule lengths for each system")
    return p


def seed_data(frame, p):
    a = frame.atoms
    groups = blocks(a, p["blocks"][frame.system])
    graphs = topology(a, groups)
    if len(set(tuple(a.numbers[g]) for g in groups)) > 1 and {"pack", "cluster"} & set(
        p["operations"]
    ):
        raise ValueError("Packing and extraction require identical ordered molecule blocks")
    if "pack" in p["operations"] and p["sizes"] and max(p["sizes"]) * len(groups[0]) > 2048:
        raise ValueError(
            "Use smaller packing sizes for the pair-distance screen (2048 atoms maximum)"
        )
    return groups, graphs


def propose(
    cfg, seeds, known, excluded, iteration, errors=None, method=None, probes=None, previous=None
):
    p = policy(cfg)
    if not seeds or any(f.role != "pool" for f in seeds + known):
        raise ValueError("Generation requires development pool parents")
    from .chemistry import vocabulary
    from .targeting import Targeting

    species = vocabulary(seeds)
    targeting = None
    if p["adaptive"]:
        if not probes or any(f.role not in ("valid", "probe") for f in probes):
            raise ValueError("Adaptive generation needs separate geometry probes")
        targeting = Targeting(known, probes, cfg["radius"], p, previous)
    prepared = [seed_data(f, p) for f in seeds]
    native = (
        cfg["cutoff"]
        if any(m["family"] not in ("pair", "network") for m in cfg.get("models", {}).values())
        else 0
    )
    seen = defaultdict(list)

    def bucket(a, key):
        return (tuple(sorted(a.numbers)), int(np.mean(key) * 1e4))

    # Store references, not O(atoms²) distance arrays for the entire candidate pool.
    for f in known + excluded:
        key = geometry_key(f.atoms)
        seen[bucket(f.atoms, key)].append(f.atoms)
    seed = cfg["seed"] + iteration
    rng = np.random.default_rng(seed)
    samples = qmc.Sobol(7, scramble=True, seed=seed).random_base2((p["attempts"] - 1).bit_length())
    rejected = Counter()
    accepted = Counter()
    candidates = []
    weights = {
        s: spec["weight"] * (1 + min(5.0, (errors or {}).get(s, 0)))
        for s, spec in cfg["systems"].items()
    }
    names = list(weights)
    cumulative = np.cumsum(list(weights.values())) / sum(weights.values())
    cumulative[-1] = 1.0
    by_system = {s: [i for i, f in enumerate(seeds) if f.system == s] for s in names}
    attempts = Counter()
    for i, u in enumerate(samples[: p["attempts"]]):
        system = names[int(np.searchsorted(cumulative, u[4]))]
        indices = by_system[system]
        idx = indices[rng.integers(len(indices))]
        parent = seeds[idx]
        groups, graphs = prepared[idx]
        op = p["operations"][int(u[5] * len(p["operations"]))]
        mode = p["modes"][int(u[6] * len(p["modes"]))]
        if targeting:
            op, mode = targeting.action(u[5])
        attempts[op] += 1
        spec = dict(p, sizes=p["sizes"] or [len(groups)])
        try:
            a, source, result = build(parent.atoms, groups, graphs, op, mode, u, spec, rng)
            minimum, contact = screen(a, parent.atoms, groups, graphs, source, result, spec, native)
            key = geometry_key(a)
            n, b = bucket(a, key)
            previous = (other for v in (b - 1, b, b + 1) for other in seen.get((n, v), ()))
            if any(np.max(abs(key - geometry_key(other))) <= 1e-5 for other in previous):
                raise Reject("duplicate")
            try:
                x = descriptor(a, species, cfg["cutoff"])
            except ValueError as exc:
                raise Reject("no_interactions") from exc
        except Reject as exc:
            rejected[str(exc)] += 1
            continue
        seen[(n, b)].append(a)
        ident = f"{system}-geo-{iteration}-{i}"
        a.info.update(
            group_id=parent.parent, role="pool", proposal_id=ident, operation=op, mode=mode
        )
        frame = Frame(ident, system, "pool", parent.parent, a, x, structure_hash(a))
        cost = (method or {}).get("cost", 1) * len(a) ** (method or {}).get(
            "size_exponent", p["size_exponent"]
        )
        row = dict(
            id=ident,
            system=system,
            mode=mode,
            operation=op,
            parent=parent.id,
            group_id=parent.parent,
            atoms=len(a),
            molecules=len(result),
            geometry=frame.digest,
            estimated_cost=cost,
            weight=weights[system],
            min_distance_A=minimum,
            min_inter_contact_A=contact,
        )
        if targeting:
            targeting.gain(frame, row)
        candidates.append((frame, row))
        accepted[op] += 1
    valid = len(candidates)
    from compact_mlff.plugins import resolve

    chosen = shortlist(
        candidates,
        np.vstack([f.x for f in known]),
        p["keep"],
        cfg["radius"],
        p["modes"],
        p["balance"],
        resolve(cfg, "generation"),
    )
    evidence = dict(
        seed=seed,
        attempted=p["attempts"],
        by_operation=dict(attempts),
        rejected=dict(rejected),
        admissible=valid,
        admissible_by_operation=dict(accepted),
        selected=[row for f, row in chosen],
        label_calls=0,
    )
    if targeting:
        evidence["targeting"] = targeting.report(chosen)
    return [f for f, row in chosen], evidence


def generate(config, out):
    """Standalone path reads geometry only. Never initialize electronic or model backends."""
    config = Path(config).resolve()
    if out.exists():
        raise ValueError("Choose a fresh output directory")
    cfg = read_config(config)
    fields(cfg, ["systems", "generation", "seed", "radius", "cutoff", "rounds"], ["plugins"])
    from compact_mlff import plugins

    plugins.validate(cfg, standalone=True)
    for k in ("seed", "rounds", "radius", "cutoff"):
        number(cfg[k], k, k in ("seed", "rounds"))
    policy(cfg)
    frames = []
    probes = []
    identity = None
    identities = plugins.identities(cfg)
    hashes = {"config": sha256(config)}
    for name, s in cfg["systems"].items():
        name_ok(name)
        fields(s, ["pool", "weight"], ["probe"])
        number(s["weight"], "weight")
        path = development_path(config.parent / s["pool"])
        hashes[name + "/pool"] = sha256(path)
        count = 0
        for a in iread(path, format="extxyz"):
            if len(a) > 2048:
                raise ValueError("Use smaller seed geometries for the pair-distance screen")
            group = a.info.get("group_id")
            if a.info.get("role") != "pool" or not isinstance(group, str) or not group:
                raise ValueError("Expected pool role and source group_id on every seed")
            identity = identity or domain(a)
            if domain(a) != identity:
                raise ValueError("Separate different formulas and boundary conditions")
            a.calc = None
            geometry_key(a)
            x = descriptor(a, sorted(set(a.numbers)), cfg["cutoff"])
            frames.append(
                Frame(f"{name}-pool-{count}", name, "pool", group, a, x, structure_hash(a))
            )
            count += 1
        if not count:
            raise ValueError("Empty seed file")
        if "probe" in s:
            probe = development_path(config.parent / s["probe"])
            hashes[name + "/probe"] = sha256(probe)
            before = len(probes)
            for index, a in enumerate(iread(probe, format="extxyz")):
                if len(a) > 2048:
                    raise ValueError("Use smaller probes for the pair-distance screen")
                if (
                    a.info.get("role") != "probe"
                    or domain(a) != identity
                    or not isinstance(a.info.get("group_id"), str)
                    or not a.info["group_id"]
                ):
                    raise ValueError("Expected role=probe, independent group and same domain")
                a.calc = None
                x = descriptor(a, sorted(set(a.numbers)), cfg["cutoff"])
                probes.append(
                    Frame(
                        f"{name}-probe-{index}",
                        name,
                        "probe",
                        a.info["group_id"],
                        a,
                        x,
                        structure_hash(a),
                    )
                )
            if len(probes) == before:
                raise ValueError("Empty probe file")
    if {f.parent for f in probes} & {f.parent for f in frames}:
        raise ValueError("Probe and pool parent groups overlap")
    if not frames:
        raise ValueError("No seed structures")
    history = []
    selected = []
    for iteration in range(cfg["rounds"]):
        batch, record = propose(
            cfg,
            frames,
            frames + selected,
            probes,
            iteration,
            probes=probes,
            previous=history[-1] if history else None,
        )
        history.append(record)
        selected.extend(batch)
    out.mkdir(parents=True)
    for name in cfg["systems"]:
        items = [f.atoms for f in selected if f.system == name]
        if items:
            export(out / f"{name}-pool.extxyz", items, format="extxyz")
    summary = dict(
        status="GENERATED" if selected else "NO_ADMISSIBLE_PROPOSALS",
        attempted=sum(h["attempted"] for h in history),
        selected=len(selected),
        label_calls=0,
        report=str(out / "generation.json"),
    )
    write(
        out / "generation.json",
        dict(
            files=hashes,
            plugins=identities,
            policy=cfg,
            rounds=history,
            summary={k: v for k, v in summary.items() if k != "report"},
        ),
    )
    write(out / "CONTENTS.json", inventory(out))
    return summary


def example(directory):
    directory.mkdir(parents=True)
    water = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    a = water + water
    a.positions[3:] += [2.9, 0, 0]
    a.info.update(role="pool", group_id="example-water-dimer")
    export(directory / "seed.extxyz", a)
    cfg = dict(
        seed=431,
        cutoff=5.0,
        radius=0.15,
        rounds=2,
        systems=dict(water=dict(pool="seed.extxyz", weight=1.0)),
        generation=dict(
            attempts=512,
            keep=12,
            blocks=dict(water=[3]),
            sizes=[1, 2, 3, 4, 6],
            operations=[
                "pack",
                "cluster",
                "stretch",
                "bend",
                "rotate",
                "translate",
                "compress",
                "coordinate",
                "distort",
            ],
            contacts_A={"O-O": 2.3, "O-H": 1.4, "H-H": 1.1},
        ),
    )
    path = directory / "generation.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dict(config=str(path), scope="geometry_only")


def verify_generation(out):
    from .storage import read

    if read(out / "CONTENTS.json") != inventory(out):
        raise ValueError("Generation evidence changed")
    record = read(out / "generation.json")
    summary = record["summary"]
    expected = {}
    for step in record["rounds"]:
        if (
            step["label_calls"] != 0
            or step["admissible"] + sum(step["rejected"].values()) != step["attempted"]
            or sum(step["by_operation"].values()) != step["attempted"]
            or len(step["selected"]) > step["admissible"]
        ):
            raise ValueError("Invalid generation accounting")
        for row in step["selected"]:
            expected[row["id"]] = row
    if len(expected) != summary["selected"] or summary["label_calls"] != 0:
        raise ValueError("Invalid shortlist")
    for path in out.glob("*-pool.extxyz"):
        for a in iread(path, format="extxyz"):
            row = expected.pop(a.info["proposal_id"])
            if (
                path.name != row["system"] + "-pool.extxyz"
                or a.info["role"] != "pool"
                or a.info["group_id"] != row["group_id"]
                or a.calc is not None
                or len(a) != row["atoms"]
            ):
                raise ValueError("Invalid generated pool")
    if expected:
        raise ValueError("Missing generated geometry")
    return dict(summary, verified=True)
