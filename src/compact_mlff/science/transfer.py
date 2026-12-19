"""Grouped chemistry screens across compatible stored development studies."""

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from ase.calculators.calculator import all_changes

from ..auto.measure import errors
from ..auto.policy import split
from ..study.calculator import StateCalculator
from ..study.chemistry import electronic_state, geometry_key, vocabulary
from ..study.control import cost
from ..study.design import neighbors, radial
from ..study.inputs import load_inputs
from ..study.schema import fields, read_config
from ..study.storage import inventory, read, write
from .grouped import partition


def identify(a):
    """A structural hint only. No oxidation state or bonding assignment."""
    if not a.pbc.any():
        return "molecular"
    z = set(a.numbers)
    if z & {3, 11, 19, 37, 55, 12, 20, 38, 56} and z & {8, 9, 17, 35, 53}:
        return "ionic_candidate"
    if z <= set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81)) | {
        3,
        11,
        12,
        13,
        19,
        20,
        37,
        38,
        55,
        56,
    }:
        return "metal_candidate"
    return (
        "periodic_water"
        if z == {1, 8} and (a.numbers == 1).sum() == 2 * (a.numbers == 8).sum()
        else "extended"
    )


def state(a):
    return [int(a.info.get("total_charge_e", 0)), int(a.info.get("spin", 0))]


def features(a, spec):
    q, s = state(a)
    electronic_state(a, dict(charge=q, spin=s))
    z = spec["species"]
    if (
        [q, s] not in spec["states"]
        or not set(a.numbers) <= set(z)
        or not (a.pbc == spec["periodic"]).all()
    ):
        raise ValueError("Unsupported electronic state, element or boundary")
    cutoff = spec["cutoff"]
    w = spec["width"]
    pairs = list(combinations_with_replacement(z, 2))
    n = len(z) + len(pairs) * w
    energy = np.zeros(n)
    energy[: len(z)] = [(a.numbers == v).sum() for v in z]
    force = np.zeros((len(a), 3, n))
    i, j, r, u = neighbors(a, cutoff, allow_empty=True)
    phi, grad = radial(r, cutoff, w)
    for k, (l, h) in enumerate(pairs):
        mask = (np.minimum(a.numbers[i], a.numbers[j]) == l) & (
            np.maximum(a.numbers[i], a.numbers[j]) == h
        )
        start = len(z) + k * w
        energy[start : start + w] = 0.5 * phi[mask].sum(0)
        np.add.at(
            force[:, :, start : start + w],
            i[mask],
            grad[mask, None, :] * u[mask, :, None],
        )
    channels = [1.0, q / len(a), s / len(a)]
    return np.concatenate([energy * t for t in channels]), np.concatenate(
        [force * t for t in channels], axis=2
    )


def correction(a, spec):
    if spec["correction"] not in ("local", "responsive"):
        raise ValueError("Unknown correction")
    if spec["correction"] == "local":
        return 0.0, np.zeros_like(a.positions)
    from .polar import Polar, settings

    b = a.copy()
    params = settings(b, spec["cutoff"])
    params["response"] = 0.25
    b.calc = Polar(params)
    return b.get_potential_energy(), b.get_forces()


class Transfer(StateCalculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, spec):
        super().__init__()
        self.spec = spec

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f = features(self.atoms, self.spec)
        de, df = correction(self.atoms, self.spec)
        self.results = dict(
            energy=float(e @ self.spec["weights"] + de),
            forces=f @ self.spec["weights"] + df,
        )


def fit(data, cutoff, kind):
    if not data or any(f.role != "pool" for f in data):
        raise ValueError("Pool-only chemistry fit")
    spec = dict(
        species=vocabulary(data),
        states=[list(k) for k in sorted({tuple(state(f.atoms)) for f in data})],
        width=8,
        cutoff=cutoff,
        periodic=bool(data[0].atoms.pbc.all()),
        correction=kind,
    )
    X = []
    y = []
    for f in data:
        a = f.atoms
        e, g = features(a, spec)
        de, dg = correction(a, spec)
        scale = np.sqrt(3 * len(a))
        X.extend([e[None, :] / len(a), g.reshape(-1, len(e)) / scale])
        y.extend(
            [
                [(a.get_potential_energy() - de) / len(a)],
                (a.get_forces() - dg).ravel() / scale,
            ]
        )
    spec["weights"] = np.linalg.lstsq(
        np.vstack([*X, 1e-4 * np.eye(len(e))]),
        np.r_[np.concatenate(y), np.zeros(len(e))],
        rcond=None,
    )[0].tolist()
    return spec


def supported(train, other):
    return set(vocabulary(other)) <= set(vocabulary(train)) and {
        tuple(state(f.atoms)) for f in other
    } <= {tuple(state(f.atoms)) for f in train}


def run(config, out):
    p = read_config(config)
    fields(p, ["studies"], ["polar"])
    if (
        not isinstance(p["studies"], dict)
        or not p["studies"]
        or type(p.get("polar", False)) != bool
    ):
        raise ValueError("Supply named studies and optional boolean polar")
    train, tune, valid = [], [], []
    files = {}
    phases = {}
    seen = {}
    contract = None
    for name, row in p["studies"].items():
        fields(row, ["study", "phase"])
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or not isinstance(row["phase"], str)
            or not row["phase"].strip()
        ):
            raise ValueError("Require study names and explicit phases")
        cfg, frames, plan = load_inputs(
            Path(config).resolve().parent / row["study"], check_engines=False
        )
        method = cfg["methods"][cfg["target"]]
        if cfg["scope"] != "development" or method["engine"] != "stored":
            raise ValueError("Stored development data required")
        match = (
            method["id"],
            cfg["cutoff"],
            cfg["accuracy"],
            bool(frames[0].atoms.pbc.all()),
        )
        if contract is not None and match != contract:
            raise ValueError(
                "Incompatible energy convention, cutoff, limits or boundaries"
            )
        contract = match
        files[name] = plan["files"]
        pool, check = partition(frames, cfg, 17)
        if sum(cost(cfg, f, cfg["target"]) for f in pool + check) > cfg.get(
            "convergence", {}
        ).get("max_cost", np.inf):
            raise ValueError("Variable-size study exceeds cost limit")
        for f in frames:
            f.id = name + "/" + f.id
            f.system = name + "/" + f.system
            phases[f.id] = row["phase"]
            key = (tuple(sorted(f.atoms.numbers)), tuple(state(f.atoms)))
            x = geometry_key(f.atoms)
            if any(abs(x - u).max() <= 1e-5 for u in seen.setdefault(key, [])):
                raise ValueError("Repeated geometry across studies")
            seen[key].append(x)
        t, u = split(pool, 17)
        train.extend(t)
        tune.extend(u)
        valid.extend(check)
    groups = [{f.parent for f in data} for data in (train, tune, valid)]
    if sum(map(len, groups)) != len(set.union(*groups)) or not supported(
        train, tune + valid
    ):
        raise ValueError(
            "Require disjoint groups and training support for every element and state"
        )
    limits = contract[2]
    out.mkdir(parents=True)
    models = {}
    scores = {}
    for name in ["local", "responsive"] if p.get("polar") else ["local"]:
        models[name] = fit(train, contract[1], name)
        scores[name] = errors(Transfer(models[name]), tune, limits)["ratio"]
    winner = min(scores, key=scores.get)
    write(out / "model.json", models[winner])
    pool = train + tune
    write(
        out / "lock.json",
        dict(
            policy=p,
            inputs=files,
            method=contract[0],
            training=[f.id for f in train],
            tuning=[f.id for f in tune],
            validation=[f.id for f in valid],
            groups=[sorted(g) for g in groups],
            scores=scores,
            winner=winner,
        ),
    )
    transfer = {}
    for axis, label in (
        ("phase", lambda f: phases[f.id]),
        (
            "formula",
            lambda f: f.atoms.get_chemical_formula(mode="hill", empirical=True),
        ),
    ):
        cases = {}
        classes = sorted({label(f) for f in pool})
        for value in classes if len(classes) > 1 else []:
            sub = [f for f in pool if label(f) == value]
            block = {f.parent for f in sub}
            remaining = [f for f in pool if f.parent not in block]
            # Fixed baseline prevents a withheld phase from selecting its own arm.
            cases[value] = (
                errors(Transfer(fit(remaining, contract[1], "local")), sub, limits)[
                    "ratio"
                ]
                if remaining and supported(remaining, sub)
                else "UNSUPPORTED"
            )
        transfer[axis] = cases
    result = dict(
        scope="development",
        application_validated=False,
        winner=winner,
        tuning=scores,
        domain_hints=sorted({identify(f.atoms) for f in train}),
        transfer=transfer,
        validation=errors(Transfer(models[winner]), valid, limits)["ratio"],
    )
    write(out / "transfer.json", result)
    write(out / "CONTENTS.json", inventory(out))
    return verify(out)


def verify(out):
    if inventory(out) != read(out / "CONTENTS.json"):
        raise ValueError("Changed transfer evidence")
    lock = read(out / "lock.json")
    r = read(out / "transfer.json")
    groups = list(map(set, lock["groups"]))
    splits = [lock[k] for k in ("training", "tuning", "validation")]
    ids = [key for split in splits for key in split]
    if (
        r["scope"] != "development"
        or r["application_validated"] is not False
        or r["tuning"] != lock["scores"]
        or set(lock["scores"]) not in ({"local"}, {"local", "responsive"})
        or r["winner"] not in lock["scores"]
        or not all(splits)
        or len(set(ids)) != len(ids)
        or len(groups) != 3
        or not all(groups)
        or sum(map(len, groups)) != len(set.union(*groups))
        or r["winner"] != lock["winner"]
        or lock["scores"][r["winner"]] != min(lock["scores"].values())
        or read(out / "model.json")["correction"] != r["winner"]
    ):
        raise ValueError("Invalid transfer decision")
    return r
