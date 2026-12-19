"""Conservative learned residuals over a train-only P20 radial reference."""

from itertools import combinations_with_replacement

import numpy as np
import torch
from ase.calculators.calculator import all_changes
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress
from torch import nn

from ..science.potential import coulomb
from ..study.calculator import StateCalculator


def edges(a, cutoff):
    if not a.pbc.any():
        i, j = np.triu_indices(len(a), 1)
        i, j = np.r_[i, j], np.r_[j, i]
        return i, j, np.zeros((len(i), 3))
    i, j, S = neighbor_list("ijS", a, cutoff)
    return i, j, S @ a.cell.array


def geometry(a, prior, edge=None):
    s = prior["basis"]
    if (
        sorted(set(a.numbers)) != s["species"]
        or a.pbc.tolist() != [prior["periodic"]] * 3
        or any(a.info.get(k, 0) != v for k, v in prior["state"].items())
    ):
        raise ValueError("Unsupported chemistry, boundary or state")
    i, j, shift = edges(a, s["cutoff"]) if edge is None else edge
    v = a.positions[j] - a.positions[i] + shift
    if not np.isfinite(v).all() or np.any(np.linalg.norm(v, axis=1) < 0.35):
        raise ValueError("Invalid atomic contact")
    z = np.searchsorted(s["species"], a.numbers)
    e, f, d = 0.0, np.zeros_like(a.positions), None
    if prior["charges"] is not None:
        e, f, d = coulomb(a, s["species"], prior["charges"])
    return dict(
        i=i,
        j=j,
        v=v,
        z=z,
        volume=a.get_volume() if prior["periodic"] else None,
        ec=e,
        fc=f,
        mu=d,
    )


def graph(raw, device, precision):
    return {
        k: torch.as_tensor(
            v, dtype=torch.long if k in ("i", "j", "z") else precision, device=device
        )
        if k in ("i", "j", "z", "v", "fc")
        else v
        for k, v in raw.items()
    }


class Residual(nn.Module):
    def __init__(self, spec, prior):
        super().__init__()
        self.spec = spec
        self.prior = prior
        self.n = len(prior["basis"]["species"])
        self.cutoff = prior["basis"]["cutoff"]
        basis = prior["basis"]["width"]
        weights = prior["weights"]
        pair = torch.zeros((self.n, self.n, basis), dtype=torch.float64)
        for k, (a, b) in enumerate(combinations_with_replacement(range(self.n), 2)):
            pair[a, b] = pair[b, a] = torch.tensor(
                weights[1 + k * basis : 1 + (k + 1) * basis], dtype=torch.float64
            )
        self.register_buffer("pair", pair)
        self.register_buffer("one", torch.eye(self.n, dtype=torch.float64))
        self.register_buffer(
            "grid", torch.linspace(0, self.cutoff, basis, dtype=torch.float64)
        )
        self.register_buffer(
            "centers",
            torch.linspace(0, spec["cutoff"], spec["radial"], dtype=torch.float64),
        )
        h = spec["width"]
        size = self.n * (1 + spec["radial"] * (1 + int(spec["family"] != "radial")))
        layers = []
        for _ in range(spec["depth"]):
            layers.extend([nn.Linear(size, h), nn.SiLU()])
            size = h
        self.body = nn.Sequential(*layers)
        if spec["family"] == "message":
            self.update = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU())
        self.output = nn.Linear(h, 1, bias=False)

    @staticmethod
    def phi(r, grid, c):
        return torch.exp(-0.5 * ((r[:, None] - grid) * ((len(grid) - 1) / c)) ** 2) * (
            0.5 + 0.5 * torch.cos(torch.pi * (r[:, None] / c).clamp(max=1))
        )

    def forward(self, g, training=False):
        i, j, z = g["i"], g["j"], g["z"]
        v = g["v"].detach().requires_grad_(True)
        r = torch.linalg.vector_norm(v, dim=1)
        ref = 0.5 * (self.phi(r, self.grid, self.cutoff) * self.pair[z[i], z[j]]).sum()
        phi = self.phi(r, self.centers, self.spec["cutoff"])
        phi = (self.one[z[j], :, None] * phi[:, None, :]).flatten(1)

        def aggregate(x):
            return x.new_zeros((len(z), *x.shape[1:])).index_add(0, i, x)

        inputs = [self.one[z], torch.log1p(aggregate(phi))]
        if self.spec["family"] != "radial":
            vector = aggregate(phi[:, :, None] * (v / r[:, None])[:, None, :])
            inputs.append(torch.log1p(vector.square().sum(-1)))
        h = self.body(torch.cat(inputs, dim=1))
        if self.spec["family"] == "message":
            m = aggregate(h[j] * phi.sum(1, keepdim=True)) / 10
            h = h + self.update(torch.cat((h, m), dim=1))
        correction = 0.1 * self.output(h).sum()
        if self.spec["repulsion"]:
            correction = correction + 10 * torch.relu(0.75 - r).pow(4).sum()
        energy = ref + correction
        grad = torch.autograd.grad(energy, v, create_graph=training)[0]
        force = aggregate(grad).index_add(0, j, -grad) + g["fc"]
        stress = None if g["volume"] is None else (v.T @ grad) / g["volume"]
        return (
            energy.double() + self.prior["weights"][0] * len(z) + g["ec"],
            force,
            stress,
        )


def payload(net):
    return dict(
        spec=net.spec,
        prior=net.prior,
        precision=str(net.grid.dtype).split(".")[-1],
        weights={k: p.detach().cpu().tolist() for k, p in net.named_parameters()},
    )


def restore(data, device="cpu"):
    dtype = {"float32": torch.float32, "float64": torch.float64}[data["precision"]]
    net = Residual(data["spec"], data["prior"]).to(device=device, dtype=dtype)
    with torch.no_grad():
        for k, p in net.named_parameters():
            value = torch.tensor(data["weights"][k], dtype=dtype, device=device)
            if p.shape != value.shape or not torch.isfinite(value).all():
                raise ValueError("Invalid neural payload")
            p.copy_(value)
    return net.eval()


class NeuralCalculator(StateCalculator):
    def __init__(self, data, device="cpu"):
        super().__init__()
        self.net = restore(data, device)
        self.single_precision = data["precision"] == "float32"
        self.device = device
        self.implemented_properties = ["energy", "forces"]
        if data["prior"]["periodic"]:
            self.implemented_properties.append("stress")
        if data["prior"]["charges"] is not None:
            self.implemented_properties.append("dipole")
        self.anchor = None

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        a = self.anchor
        if (
            a is None
            or not np.array_equal(atoms.numbers, a.numbers)
            or not np.array_equal(atoms.pbc, a.pbc)
            or not np.array_equal(atoms.cell.array, a.cell.array)
            or np.max(np.linalg.norm(atoms.positions - a.positions, axis=1)) >= 0.25
        ):
            self.edge = edges(atoms, self.net.cutoff + 0.5)
            self.anchor = atoms.copy()
        raw = geometry(atoms, self.net.prior, self.edge)
        with torch.enable_grad():
            e, f, s = self.net(graph(raw, self.device, self.net.grid.dtype))
        self.results = dict(
            energy=float(e.detach()), forces=f.detach().cpu().double().numpy()
        )
        if s is not None:
            self.results["stress"] = full_3x3_to_voigt_6_stress(
                s.detach().cpu().double().numpy()
            )
        if raw["mu"] is not None:
            self.results["dipole"] = raw["mu"]
        if not all(np.isfinite(v).all() for v in self.results.values()):
            raise ValueError("Nonfinite prediction")


def prune(model):
    """Keep the strongest output channels throughout the residual network."""
    w = model["spec"]["width"]
    keep = np.sort(
        np.argsort(-np.abs(model["weights"]["output.weight"][0]), kind="stable")[
            : max(1, w - w // 4)
        ]
    )
    result = dict(model, spec=dict(model["spec"], width=len(keep)), weights={})
    for key, value in model["weights"].items():
        x = np.asarray(value)
        if key == "output.weight":
            x = x[:, keep]
        else:
            x = x[keep]
            if key == "update.0.weight":
                x = x[:, np.r_[keep, keep + w]]
            elif x.ndim == 2 and key != "body.0.weight":
                x = x[:, keep]
        result["weights"][key] = x.tolist()
    return payload(restore(result))


def breakdown(calc, atoms):
    """Median cold neighbor build, tensor preparation and conservative evaluation."""
    from time import perf_counter

    def clock():
        if calc.device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    samples = []
    for _ in range(4):
        start = clock()
        edge = edges(atoms, calc.net.cutoff + 0.5)
        t = clock()
        g = graph(
            geometry(atoms, calc.net.prior, edge), calc.device, calc.net.grid.dtype
        )
        u = clock()
        calc.net(g)
        samples.append([t - start, u - t, clock() - u])
    times = dict(
        zip(
            ("neighbors", "inputs", "energy_forces"),
            (1000 * np.median(samples[1:], axis=0)).tolist(),
        )
    )
    return dict(ms=times, bottleneck=max(times, key=times.get))
