"""Development-only molecular dynamics monitoring, acquisition and candidate gates."""

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write as export

from ..physics.base import content_hash
from ..physics.cache import structure_hash
from ..study.chemistry import geometry_key
from ..study.design import descriptor, neighbors
from ..study.inputs import Frame
from ..study.methods import Ledger, fingerprints
from ..study.schema import fields, number
from ..study.storage import write
from ..uncertainty.risk import RiskModel
from .bridge import Native, export_model


def monitor(train, cfg):
    labels = {
        f.id: dict(energy=f.atoms.get_potential_energy(), forces=f.atoms.get_forces())
        for f in train
    }
    return RiskModel(train, labels, cfg)


def inspect(a, parent, risk, policy):
    b = a.copy()
    b.info = dict(role="proposal", group_id=parent.parent, parent_id=parent.id)
    x = descriptor(b, risk.species, risk.cutoff)
    digest = structure_hash(b)
    frame = Frame("md-" + digest, parent.system, "probe", parent.parent, b, x, digest)
    row = risk.predict(frame)
    ratios = [
        max(t["spread"] / policy["spread_meV_A"], t["novelty"] / policy["radius"])
        for t in row["atoms"]
    ]
    index = int(np.argmax(ratios))
    return dict(
        geometry=digest,
        score=max(ratios),
        atom=index,
        novelty=row["novelty"],
        spread_meV_A=max(t["spread"] for t in row["atoms"]),
        proxy=row["model_id"],
        trigger=max(ratios) > 1,
    )


def propose(a, parent, risk, p, seen, seed):
    """Screen local displacements around the worst atom without assigning labels."""
    index = inspect(a, parent, risk, p)["atom"]
    rng = np.random.default_rng(seed)
    accepted = []
    for k in range(p["attempts"] + 1):
        b = a.copy()
        b.info = dict(role="proposal", group_id=parent.parent, parent_id=parent.id)
        if k:
            direction = rng.normal(size=3)
            b.positions[index] += (
                direction
                / np.linalg.norm(direction)
                * rng.uniform(0.01, p["displacement_A"])
            )
        try:
            key = geometry_key(b)
            _, _, r, _ = neighbors(b, risk.cutoff)
            if r.min() < p["min_contact_A"] or any(
                np.max(abs(key - other)) <= 1e-5 for other in seen
            ):
                continue
            row = inspect(b, parent, risk, p)
        except ValueError:
            continue
        row["source"] = "endpoint" if k == 0 else "local_displacement"
        accepted.append((b, row))
        seen.append(key)
    return sorted(
        accepted,
        key=lambda item: (item[1]["source"] == "endpoint", item[1]["score"]),
        reverse=True,
    )


def ledger(root, p, cfg, train, gpu):
    ref = p.get("reference")
    if ref is None:
        return None
    fields(ref, ["engine", "settings", "cost"])
    number(ref["cost"], "cost")
    if not isinstance(ref["settings"], dict):
        raise TypeError("Require reference settings")
    target = cfg["methods"][cfg["target"]]["id"]
    if ref["engine"] == "morse":
        if target != "synthetic-morse-v1":
            raise ValueError("Morse is restricted to the synthetic example")
        from ase.calculators.morse import MorsePotential

        for f in train:
            b = f.atoms.copy()
            b.calc = MorsePotential(**ref["settings"])
            if (
                abs(b.get_potential_energy() - f.atoms.get_potential_energy()) > 1e-7
                or np.max(abs(b.get_forces() - f.atoms.get_forces())) > 1e-6
            ):
                raise ValueError("Synthetic reference mismatch")
    elif ref["engine"] != "qe" or gpu is None:
        raise ValueError("Live periodic reference requires QE and a reserved GPU")
    c = dict(
        methods={"target": ref},
        target="target",
        budget=dict(max_calls=p["max_labels"]),
        convergence=dict(max_cost=p["max_cost"]),
    )
    hashes = fingerprints(c, root, gpu)
    if ref["engine"] == "qe" and hashes["target"] != target:
        raise ValueError("QE implementation or settings differ from stored reference")
    return Ledger(root, c, gpu, hashes)


def acquire(book, b, parent, risk):
    digest = structure_hash(b)
    frame = Frame(
        "md-" + digest,
        parent.system,
        "pool",
        parent.parent,
        b.copy(),
        descriptor(b, risk.species, risk.cutoff),
        digest,
    )
    frame.atoms.info.update(role="pool", method=parent.atoms.info["method"])
    # An interrupted external calculation may have spent its budget already.
    if book.cfg["methods"]["target"]["engine"] == "qe":
        path = book.root / "labels" / "target" / frame.id
        if path.exists() and not (path / "verified.json").exists():
            raise ValueError(
                "Unresolved QE attempt. Reconcile its cost before retrying."
            )
        write(
            path / "reservation.json",
            dict(geometry=digest, method=book.methods["target"]),
        )
    point = book.get(frame, "target")
    frame.atoms.calc = SinglePointCalculator(
        frame.atoms, energy=point["energy"], forces=np.asarray(point["forces"])
    )
    return frame


def retrain(folder, base, train, tune, lib, cfg, p, seed):
    """Refit a student with a frozen prior. Score on development tuning groups only."""
    from ..auto import distill, measure, training
    from ..auto.workflow import settings

    data = [distill.reference(f, base["prior"]) for f in train]
    spec = base["spec"]
    binding = content_hash(
        [
            base,
            [
                (f.digest, d["energy"], d["forces"].tolist())
                for f, d in zip(train, data)
            ],
        ]
    )
    epochs = p["epochs"]
    policy = settings({})
    policy.update(epochs=[epochs], checkpoint=1)
    new, _ = training.train(
        folder / "student.pt",
        spec,
        base["prior"],
        data,
        [],
        epochs,
        seed,
        "cpu",
        policy,
        binding,
    )
    payload(folder / "trial.cmlff", new)
    write(folder / "trial.json", new)
    with Native(folder / "trial.cmlff", lib) as calc:
        result = measure.errors(calc, tune, cfg["accuracy"])
    return result


def payload(path, model):
    import tempfile

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        from pathlib import Path

        f = export_model(model, Path(tmp) / "model.cmlff")
        if path.exists() and f.read_bytes() != path.read_bytes():
            raise ValueError("Changed model while resuming")
        f.replace(path)


def shortlist(folder, options):
    if options:
        export(folder / "proposals.extxyz", [b for b, _ in options], format="extxyz")
    write(folder / "proposals.json", [row for _, row in options])


def improves(before, after):
    return (
        after["ratio"] <= 1
        and after["ratio"] < before["ratio"]
        and set(before["systems"]) == set(after["systems"])
        and all(
            after["systems"][k]["ratio"] <= row["ratio"]
            for k, row in before["systems"].items()
        )
    )
