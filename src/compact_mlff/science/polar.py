"""Small differentiable ASE model. Distances in Å, energies in eV, dipoles in eÅ."""

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress

D = torch.float64
COULOMB = 14.399645478


def settings(atoms, cutoff=5.0, shell=3):
    """Initial values are illustrative fit parameters, not atomic reference data."""
    return dict(
        species=sorted(set(map(int, atoms.numbers))),
        cutoff=float(cutoff),
        shell=shell,
        periodic=bool(atoms.pbc.all()),
        charge=int(atoms.info.get("total_charge_e", 0)),
        spin=int(atoms.info.get("spin", 0)),
        chi=[float(z) ** 0.5 for z in sorted(set(atoms.numbers))],
        weights=[0.0] * 8,
    )


def charges(x, cell, chi, spec):
    n = len(x)
    sigma = 0.65
    eye = torch.eye(n, dtype=D, device=x.device)
    if spec["periodic"]:
        if spec["charge"] or torch.det(cell) <= 0:
            raise ValueError("Require neutral right-handed periodic cell")
        shell = spec["shell"]
        if type(shell) != int or not 1 <= shell <= 12:
            raise ValueError("Invalid reciprocal shell")
        indices = torch.arange(-shell, shell + 1, dtype=D, device=x.device)
        grid = torch.cartesian_prod(indices, indices, indices)
        g = 2 * torch.pi * grid[grid.square().sum(1) > 0] @ torch.linalg.inv(cell).T
        g2 = g.square().sum(1)
        kernel = 4 * torch.pi / torch.det(cell) * torch.exp(-(sigma**2) * g2) / g2
        phase = x @ g.T
        J = sum((m * kernel) @ m.T for m in (phase.cos(), phase.sin()))
    else:
        r = ((x[:, None] - x[None, :]).square().sum(-1) + eye).sqrt()
        J = torch.erf(r / (2 * sigma)) / r * (1 - eye) + eye / (np.sqrt(np.pi) * sigma)
    H = COULOMB * J + 8 * eye
    one = torch.ones_like(chi)
    y, u = torch.linalg.solve(H, torch.stack([-chi, one], 1)).T
    q = y + u * ((spec["charge"] - y.sum()) / u.sum())
    return q, chi @ q + 0.5 * q @ H @ q


def predict(a, spec, parameters=None, device="cpu"):
    pbc = spec["periodic"]
    if (
        not len(a)
        or not (a.pbc == pbc).all()
        or any(
            a.info.get(k, 0) != spec[key]
            for k, key in (("total_charge_e", "charge"), ("spin", "spin"))
        )
    ):
        raise ValueError("Incompatible state")
    ids = [spec["species"].index(z) for z in a.numbers]
    if parameters is None:
        parameters = torch.tensor(spec["chi"] + spec["weights"], dtype=D, device=device)
    rc = spec["cutoff"]
    if not 0 < rc < 100:
        raise ValueError("Invalid cutoff")
    xyz = torch.tensor(a.positions, dtype=D, device=device, requires_grad=True)
    strain = torch.zeros((3, 3), dtype=D, device=device, requires_grad=True)
    eye = torch.eye(3, dtype=D, device=device)
    x = xyz @ (eye + strain)
    cell = torch.tensor(a.cell.array, dtype=D, device=device) @ (eye + strain)
    i, j, S = neighbor_list("ijS", a, rc)
    i, j = (torch.as_tensor(index, device=device) for index in (i, j))
    v = x[j] - x[i] + torch.tensor(S, dtype=D, device=device) @ cell
    r = v.norm(dim=1)
    if (r < 0.15).any():
        raise ValueError("Overlapping atoms")
    z = torch.tensor(a.numbers, dtype=D, device=device)
    scale = 0.88534 * 0.529177 / (z[i] ** 0.23 + z[j] ** 0.23)
    phi = sum(
        c * torch.exp(-b * r / scale)
        for c, b in (
            (0.1818, 3.2),
            (0.5099, 0.9423),
            (0.2802, 0.4029),
            (0.02817, 0.2016),
        )
    )
    switch = 0.5 * (1 + (torch.pi * r / rc).cos())
    core = 0.5 * COULOMB * z[i] * z[j] * phi / r * torch.exp(-((r / 0.65) ** 4))
    disp = -0.5 * (z[i] * z[j]).sqrt() / (r**6 + 2.5**6)
    unit = v / r[:, None]
    radial = switch * torch.exp(-r) * (z[j] ** 0.25)

    def reduce(t):
        return torch.zeros((len(a), *t.shape[1:]), dtype=D, device=device).index_add(
            0, torch.as_tensor(i, device=device), t
        )

    # Geometry-dependent electronegativity. Keep the charge solve inside the
    # derivative graph so the local response enters both forces and stress.
    chi = parameters[ids] + spec.get("response", 0.0) * reduce(radial)
    q, ec = charges(x, cell, chi, spec)
    vec = reduce(radial[:, None] * unit)
    mat = reduce(
        radial[:, None, None] * (unit[:, :, None] * unit[:, None, :] - eye / 3)
    )
    features = torch.stack(
        [
            x.new_tensor(len(a)),
            radial.sum(),
            (radial * torch.exp(-r)).sum(),
            reduce(radial).square().sum(),
            vec.square().sum(),
            mat.square().sum(),
            ((mat @ mat) * mat).sum(),
            torch.einsum("ni,nij,nj->", vec, mat, vec),
        ]
    )
    energy = (
        ec
        + ((core + disp) * switch).sum()
        + features @ parameters[len(spec["species"]) :]
    )
    dx, ds = torch.autograd.grad(
        energy, (xyz, strain), create_graph=parameters.requires_grad
    )
    result = dict(energy=energy, forces=-dx, charges=q)
    if pbc:
        result["stress"] = (ds + ds.T) / (2 * a.get_volume())
    else:
        result["dipole"] = q @ (
            x - x.new_tensor(a.info.get("dipole_origin_A", [0.0, 0.0, 0.0]))
        )
    if not all(torch.isfinite(y).all() for y in result.values()):
        raise ValueError("Nonfinite polar prediction")
    return result


class Polar(Calculator):
    implemented_properties = ["energy", "forces", "stress", "dipole", "charges"]

    def __init__(self, spec, device="cpu"):
        self.device = device
        super().__init__()
        self.spec = spec

    def check_state(self, atoms, tol=1e-15):
        return super().check_state(atoms, tol) + [
            k
            for k in ("total_charge_e", "spin")
            if self.atoms is not None
            and self.atoms.info.get(k, 0) != atoms.info.get(k, 0)
        ]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            k: v.detach().cpu().numpy()
            for k, v in predict(self.atoms, self.spec, device=self.device).items()
        }
        self.results["energy"] = float(self.results["energy"])
        if "stress" in self.results:
            self.results["stress"] = full_3x3_to_voigt_6_stress(self.results["stress"])


def fit(train, cutoff, steps):
    if (
        not train
        or any(f.role != "pool" for f in train)
        or type(steps) != int
        or steps < 1
    ):
        raise ValueError("Require pool frames and positive optimization steps")
    spec = settings(train[0].atoms, cutoff)
    spec["weights"][0] = float(
        np.mean([f.atoms.get_potential_energy() / len(f.atoms) for f in train])
    )
    theta = torch.tensor(spec["chi"] + spec["weights"], dtype=D, requires_grad=True)
    solver = torch.optim.LBFGS([theta], max_iter=steps, line_search_fn="strong_wolfe")

    def loss():
        solver.zero_grad()
        energies = []
        total = 0
        for f in train:
            a = f.atoms
            row = predict(a, spec, theta)
            e = (row["energy"] - a.get_potential_energy()) / len(a)
            energies.append(e)
            total = (
                total
                + e**2
                + (row["forces"] - torch.tensor(a.get_forces())).square().mean()
            )
            if "stress" in a.calc.results:
                total = (
                    total
                    + (
                        (row["stress"] - torch.tensor(a.get_stress(voigt=False)))
                        * a.get_volume()
                        / len(a)
                    )
                    .square()
                    .mean()
                )
            if "dipole" in a.calc.results:
                total = (
                    total
                    + (row["dipole"] - torch.tensor(a.get_dipole_moment()))
                    .square()
                    .mean()
                )
        value = (
            total / len(train)
            + torch.stack(energies).var(unbiased=False)
            + 1e-7 * theta.square().sum()
        )
        value.backward()
        return value

    solver.step(loss)
    n = len(spec["species"])
    spec.update(
        chi=theta[:n].tolist(), weights=theta[n:].tolist(), loss=float(loss().detach())
    )
    return spec
