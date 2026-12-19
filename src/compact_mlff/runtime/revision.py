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
from ..study.storage import read, write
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
    neural = {}
    if hasattr(risk, "bound"):
        values = risk.bound.upper(b)
        ratios = np.maximum(
            ratios, values / policy["calibration"]["limit_meV_A"]
        ).tolist()
        neural = dict(
            neural_upper_meV_A=float(values.max()), neural_model=risk.bound.digest
        )
    index = int(np.argmax(ratios))
    return dict(
        geometry=digest,
        score=max(ratios),
        atom=index,
        novelty=row["novelty"],
        spread_meV_A=max(t["spread"] for t in row["atoms"]),
        proxy=row["model_id"],
        trigger=max(ratios) > 1,
        **neural,
    )


def propose(a, parent, risk, p, seen, seed, event=None):
    """Screen local displacements around the worst atom without assigning labels."""
    index = (event or inspect(a, parent, risk, p))["atom"]
    rng = np.random.default_rng(seed)
    accepted = []
    for k in range(p["attempts"] + 1):
        b = a.copy()
        b.info = dict(role="proposal", group_id=parent.parent, parent_id=parent.id)
        focused = event is not None and event["physical"]["warning"] and k > 0
        if focused:
            from .guard import shift

            b = shift(
                a,
                event["physical"],
                (-1) ** k
                * p["displacement_A"]
                * ((k + 1) // 2)
                / ((p["attempts"] + 1) // 2),
            )
            b.info.update(group_id=parent.parent, parent_id=parent.id)
        elif k:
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
        row["source"] = (
            "endpoint"
            if k == 0
            else "physical_scan"
            if focused
            else "local_displacement"
        )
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
    if p.get("archived_method", target) != target:
        raise ValueError("Archived QE provenance differs from stored method")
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
    if book.cfg["methods"]["target"]["engine"] == "qe":
        write(path / "xml-check.json", check_qe(book.root, frame.id, point))
    frame.atoms.calc = SinglePointCalculator(
        frame.atoms, energy=point["energy"], forces=np.asarray(point["forces"])
    )
    return frame


def retrain(folder, base, train, tune, lib, cfg, p, seed):
    """Refit a student with a frozen prior. Score on development tuning groups only."""
    from ..auto import distill, measure, training
    from ..auto.policy import settings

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


def check_qe(out, acquisition, point):
    """Verify the external calculation against the acquisition on audit."""
    from ..data.split import sha256

    root = out / "labels" / "target" / acquisition
    raw = point["raw"]
    directory = root / raw["directory"]
    if directory.parent != root or not directory.name.startswith("qe-"):
        raise ValueError("Invalid QE directory")
    data = read(directory / "result.json")
    reservation = read(root / "reservation.json")
    if (
        reservation["method"] != content_hash(data["provenance"])
        or reservation["method"] != point["binding"]["method"]
        or reservation["geometry"] != data["structure_sha256"]
        or acquisition != "md-" + reservation["geometry"]
        or data["energy_eV"] != point["energy"]
        or data["forces_eV_per_A"] != point["forces"]
        or data["units"] != ["eV", "eV/angstrom"]
        or any(
            sha256(directory / k) != raw["files"][k]
            for k in ("result.json", "engine.log", "reference.extxyz", "request.json")
        )
    ):
        raise ValueError("Invalid QE reference evidence")
    check = qe_xml(directory, data)
    if (root / "xml-check.json").exists() and read(root / "xml-check.json") != check:
        raise ValueError("Changed QE XML evidence")
    return check


def qe_xml(directory, data):
    """Cross-check the text reader against converged QE XML in atomic units."""
    from xml.etree import ElementTree

    from ase.io.espresso import units as qe_units

    from ..data.split import sha256

    file = directory / "scratch/pwscf.save/data-file-schema.xml"
    output = ElementTree.parse(file).find("output")
    if output is None or output.findtext(".//convergence_achieved") != "true":
        raise ValueError("Missing QE XML convergence")
    e = float(output.findtext("total_energy/etot")) * qe_units.Hartree
    f = np.asarray(output.findtext("forces").split(), dtype=float).reshape(-1, 3)
    f *= qe_units.Hartree / qe_units.Bohr
    if f.shape != np.shape(data["forces_eV_per_A"]):
        raise ValueError("Incorrect QE force count")
    de = abs(e - data["energy_eV"])
    df = float(np.max(abs(f - data["forces_eV_per_A"])))
    if not (de < 1e-6 and df < 1e-6):
        raise ValueError("QE XML differs from exported label")
    return dict(
        xml=sha256(file),
        input=sha256(directory / "pw.in"),
        energy_diff_eV=de,
        max_force_diff_eV_A=df,
    )


def repair_passes(old, performance, prior, anchors, fit, acquired):
    return (
        improves(old, performance)
        and prior <= anchors * 1.01 + 1e-10
        and fit < acquired
    )


def choose_repair(results):
    return min(
        results, key=lambda r: (not r["eligible"], r["tuning"]["ratio"], r["anchors"])
    )


def repair(folder, base, train, tune, lib, cfg, p, seed, old):
    """Warm start both alternatives. Replay historical references and guard prior performance."""
    from ..auto import distill, measure, training
    from ..auto.neural import NeuralCalculator
    from ..auto.policy import settings

    data = [distill.reference(f, base["prior"]) for f in train]
    data[-1]["weight"] = 2.0
    before = NeuralCalculator(base, "cpu")

    def regression(calc, batch):
        return measure.errors(calc, batch, cfg["accuracy"])["ratio"]

    anchors = regression(before, train[:-1])
    acquired = regression(before, train[-1:])
    results = []
    models = {}
    for key in ("head", "full"):
        policy = settings({})
        policy.update(
            epochs=[p["epochs"]], checkpoint=1, _initial=base, _head_only=key == "head"
        )
        binding = content_hash(
            [
                base,
                key,
                [
                    (f.digest, d["energy"], d["forces"].tolist())
                    for f, d in zip(train, data, strict=True)
                ],
            ]
        )
        new, _ = training.train(
            folder / (key + ".pt"),
            base["spec"],
            base["prior"],
            data,
            [],
            p["epochs"],
            seed,
            "cpu",
            policy,
            binding,
        )
        models[key] = new
        model_path = folder / (key + ".cmlff")
        payload(model_path, new)
        with Native(model_path, lib) as calc:
            performance = measure.errors(calc, tune, cfg["accuracy"])
            prior = regression(calc, train[:-1])
            fit = regression(calc, train[-1:])
        ok = repair_passes(old, performance, prior, anchors, fit, acquired)
        results.append(
            dict(
                strategy=key,
                tuning=performance,
                anchors=prior,
                acquired=fit,
                eligible=ok,
            )
        )
    choice = choose_repair(results)
    model = models[choice["strategy"]]
    payload(folder / "trial.cmlff", model)
    write(folder / "trial.json", model)
    write(
        folder / "repair.json",
        dict(
            previous_anchors=anchors,
            previous_acquired=acquired,
            trials=results,
            choice=choice["strategy"],
        ),
    )
    return choice["tuning"], choice["eligible"]
