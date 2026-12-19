"""Element-resolved invariant random-feature network with a fitted linear energy head.

The hidden layers stay frozen. Differentiate their local features with respect
to each directed displacement, then scatter equal and opposite force terms.
"""

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from .chemistry import vocabulary
from .design import neighbors, radial


def weights(spec):
    rng = np.random.default_rng(spec["seed"])
    count = len(spec["species"])
    size = count * (1 + spec["radial"] * (1 + int(spec["angular"])))
    layers = []
    for _ in range(spec["depth"]):
        width = spec["width"]
        layers.append(
            (rng.normal(size=(size, width)) / np.sqrt(size), rng.normal(size=width) * 0.25)
        )
        size = width
    return layers


def features(a, spec, layers):
    zs = spec["species"]
    if set(a.numbers) - set(zs):
        raise ValueError("Unknown species")
    n = len(a)
    central = (a.numbers[:, None] == np.array(zs)).astype(float)
    i, j, r, u = neighbors(a, spec["cutoff"], allow_empty=True)
    phi, grad = radial(r, spec["cutoff"], spec["radial"])
    # For each neighbor species accumulate scalar and vector radial moments.
    cols = [central]
    vectors = []
    for k in range(len(zs)):
        mask = central[j, k, None]
        block = np.zeros((n, phi.shape[1]))
        np.add.at(block, i, phi * mask)
        cols.append(block)
        if spec["angular"]:
            vec = np.zeros((*block.shape, 3))
            np.add.at(vec, i, (phi * mask)[:, :, None] * u[:, None, :])
            cols.append((vec**2).sum(axis=-1))
            vectors.append(vec)
    x = np.column_stack(cols)
    activations = []
    for w, b in layers:
        x = np.tanh(x @ w + b)
        activations.append(x)
    # d each output channel / d input features per central atom.
    jac = None
    for (w, _), y in reversed(list(zip(layers, activations, strict=True))):
        scale = 1 - y * y
        jac = w[None, :, :] * scale[:, None, :] if jac is None else w @ (scale[:, :, None] * jac)
    forces = np.zeros((n, 3, x.shape[1]))
    col = len(zs)
    for k in range(len(zs)):
        edges = np.flatnonzero(central[j, k])
        for start in range(0, len(edges), 256):
            e = edges[start : start + 256]
            t = i[e]
            axis = u[e, None, :]
            d = grad[e, :, None] * axis
            if spec["angular"]:
                v = vectors[k][t]
                proj = (v * axis).sum(axis=-1, keepdims=True)
                angular = 2 * (proj * d + (phi[e] / r[e, None])[:, :, None] * (v - proj * axis))
                d = np.concatenate((d, angular), axis=1)
            derivative = d.transpose(0, 2, 1) @ jac[t, col : col + d.shape[1]]
            np.add.at(forces, t, derivative)
            np.add.at(forces, j[e], -derivative)
        col += phi.shape[1] * (1 + int(spec["angular"]))
    return np.r_[central.sum(axis=0), x.sum(axis=0)], np.pad(forces, ((0, 0), (0, 0), (len(zs), 0)))


def train(frames, labels, spec, seed, cutoff):
    model = dict(spec, species=vocabulary(frames), seed=seed, cutoff=spec.get("cutoff", cutoff))
    layers = weights(model)
    rows, targets = [], []
    for f in frames:
        e, force = features(f.atoms, model, layers)
        point = labels[f.id]
        n = len(f.atoms)
        rows.extend([e[None, :] / n, force.reshape(-1, len(e)) / np.sqrt(3 * n)])
        targets.extend([[point["energy"] / n], np.ravel(point["forces"]) / np.sqrt(3 * n)])
    reg = np.eye(len(e)) * model.get("ridge", 1.0e-4)
    reg[: len(model["species"])] = 0
    matrix = np.vstack([*rows, reg])
    y = np.r_[np.concatenate(targets), np.zeros(len(e))]
    model["coefficients"] = np.linalg.lstsq(matrix, y, rcond=None)[0].tolist()
    return model


class NetworkCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.layers = weights(spec)

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, forces = features(atoms, self.spec, self.layers)
        self.results = dict(
            energy=float(energy @ self.spec["coefficients"]),
            forces=forces @ self.spec["coefficients"],
        )
