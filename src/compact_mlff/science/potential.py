"""P20. Conservative radial and quadratic neighbor-density fits in ASE units."""

from itertools import combinations_with_replacement
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from ..study.design import radial, neighbors


def basis(a, species, cutoff, width, embedded):
    """Energy basis and its negative position and positive strain derivatives."""
    if sorted(set(a.numbers)) != species:
        raise ValueError("Use the fitted element vocabulary")
    i, j, r, u = neighbors(a, cutoff, allow_empty=True)
    phi, d = radial(r, cutoff, width)
    pairs = list(combinations_with_replacement(species, 2))
    size = 1 + width * len(pairs) * (1 + int(embedded))
    e = np.zeros(size)
    e[0] = len(a)
    f = np.zeros((len(a), 3, size))
    s = np.zeros((6, size))
    lo = np.minimum(a.numbers[i], a.numbers[j])
    hi = np.maximum(a.numbers[i], a.numbers[j])
    for k, (z, w) in enumerate(pairs):
        mask = (lo == z) & (hi == w)
        left, right = i[mask], j[mask]
        direction = u[mask]
        g = phi[mask]
        derivatives = [(g.sum(0) * 0.5, d[mask] * 0.5)]
        if embedded:
            rho = np.zeros((len(a), width))
            np.add.at(rho, left, g)
            derivatives.append(((rho * rho).sum(0) * 0.5, d[mask] * rho[left]))
        for block, (energy, grad) in enumerate(derivatives):
            first = 1 + (block * len(pairs) + k) * width
            sl = slice(first, first + width)
            e[sl] = energy
            vectors = direction[:, :, None] * grad[:, None, :]
            np.add.at(f[:, :, sl], left, vectors)
            np.add.at(f[:, :, sl], right, -vectors)
            if a.pbc.all():
                tensor = np.einsum(
                    "ij,ik,il->ljk", direction, direction, grad * r[mask, None]
                )
                s[:, sl] = full_3x3_to_voigt_6_stress(tensor).T / a.get_volume()
    return e, f, s


def dipole_matrix(a, species):
    origin = np.asarray(a.info.get("dipole_origin_A", np.zeros(3)))
    if a.pbc.any() or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(
            "Molecular dipoles require an isolated frame and finite origin"
        )
    return (a.positions - origin).T @ (a.numbers[:, None] == species)


def infer_charges(frames, species):
    """Fixed element charges constrained to the system charge. Fit on train only."""
    a = frames[0].atoms
    n = np.array([sum(a.numbers == z) for z in species])
    q = a.info.get("total_charge_e", 0)
    if q and any("dipole_origin_A" not in f.atoms.info for f in frames):
        raise ValueError("Charged dipoles require explicit origins")
    D = np.vstack([dipole_matrix(f.atoms, species) for f in frames])
    p = np.concatenate([f.atoms.get_dipole_moment() for f in frames])
    proj = np.eye(len(n)) - np.outer(n, n) / (n @ n)
    base = q * n / (n @ n)
    result = base + proj @ np.linalg.lstsq(D @ proj, p - D @ base, rcond=1e-10)[0]
    if not np.isfinite(result).all() or np.max(abs(result)) > 5:
        raise ValueError("Unstable dipole fit")
    return result.tolist()


def coulomb(a, species, charges):
    if a.pbc.any():
        raise ValueError("Isolated electrostatics only")
    q = (a.numbers[:, None] == species) @ charges
    if abs(q.sum() - a.info.get("total_charge_e", 0)) > 1e-7:
        raise ValueError("Incompatible molecular charge")
    i, j = np.triu_indices(len(a), 1)
    v = a.positions[i] - a.positions[j]
    r = np.linalg.norm(v, axis=1)
    if np.min(r) < 0.35:
        raise ValueError("Atomic overlap")
    energy = 14.399645478 * q[i] * q[j] / r
    force = np.zeros_like(a.positions)
    terms = v * (energy / r**2)[:, None]
    np.add.at(force, i, terms)
    np.add.at(force, j, -terms)
    return energy.sum(), force, dipole_matrix(a, species) @ charges


class Potential(Calculator):
    implemented_properties = ["energy", "forces", "stress", "dipole"]

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.implemented_properties = (
            ["energy", "forces"]
            + (["stress"] if spec["periodic"] else [])
            + (["dipole"] if spec["charges"] is not None else [])
        )

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        p = self.spec
        if (
            atoms.pbc.tolist() != [p["periodic"]] * 3
            or atoms.get_chemical_formula(mode="hill", empirical=p["periodic"])
            != p["composition"]
            or any(atoms.info.get(k, 0) != v for k, v in p["state"].items())
        ):
            raise ValueError("Outside fitted composition or electronic state")
        E, F, S = basis(atoms, **p["basis"])
        w = p["weights"]
        self.results = dict(energy=float(E @ w), forces=F @ w)
        if p["periodic"]:
            self.results["stress"] = S @ w
        if p["charges"] is not None:
            e, f, mu = coulomb(atoms, p["basis"]["species"], p["charges"])
            self.results["energy"] += e
            self.results["forces"] += f
            self.results["dipole"] = mu


class Fits:
    """Cache geometry derivatives separately from labels. No fit uses validation frames."""

    def __init__(self, pool, cutoff):
        if not pool or any(f.role != "pool" for f in pool):
            raise ValueError("Supply development pool only")
        self.species = sorted(map(int, set(pool[0].atoms.numbers)))
        self.cutoff = cutoff
        self.cache = {}
        self.fits = {}

    def features(self, f, arm):
        key = (f.id, arm["width"], arm["embedded"])
        args = dict(
            species=self.species,
            cutoff=self.cutoff,
            width=arm["width"],
            embedded=arm["embedded"],
        )
        if key not in self.cache:
            self.cache[key] = basis(f.atoms, **args)
        return args, self.cache[key]

    def fit(self, frames, arm):
        if not frames or any(f.role != "pool" for f in frames):
            raise ValueError("Pool-only fit required")
        key = (tuple(sorted(f.id for f in frames)), tuple(sorted(arm.items())))
        if key in self.fits:
            return self.fits[key]
        qs = infer_charges(frames, self.species) if arm["dipole"] else None
        x, y, energy, labels = [], [], [], []
        for f in sorted(frames, key=lambda r: r.id):
            a = f.atoms
            args, (E, F, S) = self.features(f, arm)
            e, force = a.get_potential_energy(), a.get_forces()
            if qs is not None:
                ec, fc, _ = coulomb(a, self.species, qs)
                e -= ec
                force = force - fc
            energy.append(E / len(a))
            labels.append(e / len(a))
            scale = np.sqrt(3 * len(a))
            x.append(F.reshape(-1, len(E)) / scale)
            y.append(force.ravel() / scale)
            if arm["stress"]:
                # Convert stress to energy per atom at unit strain.
                factor = a.get_volume() / len(a) / np.sqrt(6)
                x.append(S * factor)
                y.append(a.get_stress() * factor)
        X, Y = np.array(energy), np.array(labels)
        x.append(X)
        y.append(Y)
        if arm["relative"]:
            # Centered rows equal all pairwise differences with normalized weight.
            x.append(arm["relative"] * (X - X.mean(0)))
            y.append(arm["relative"] * (Y - Y.mean()))
        penalty = np.eye(X.shape[1]) * arm["ridge"]
        penalty[0, 0] = 0
        x.append(penalty)
        y.append(np.zeros(len(penalty)))
        weights = np.linalg.lstsq(np.vstack(x), np.concatenate(y), rcond=None)[0]
        spec = dict(
            basis=args,
            weights=weights.tolist(),
            charges=qs,
            periodic=bool(a.pbc.all()),
            composition=a.get_chemical_formula(
                mode="hill", empirical=bool(a.pbc.all())
            ),
            state={k: int(a.info.get(k, 0)) for k in ("total_charge_e", "spin")},
        )
        self.fits[key] = spec
        return spec

    def errors(self, frames, spec, arm):
        rows = []
        for f in frames:
            a = f.atoms
            _, (E, F, S) = self.features(f, arm)
            w = spec["weights"]
            e = E @ w
            force = F @ w
            extra = {}
            if spec["charges"] is not None:
                de, df, mu = coulomb(a, self.species, spec["charges"])
                e += de
                force += df
                extra["dipole_eA"] = float(np.linalg.norm(mu - a.get_dipole_moment()))
            if arm["stress"]:
                extra["stress_eV_A3"] = float(
                    np.sqrt(np.mean((S @ w - a.get_stress()) ** 2))
                )
            delta = 1000 * (force - a.get_forces())
            rows.append(
                dict(
                    id=f.id,
                    group=f.parent,
                    system=f.system,
                    energy_meV_atom=float(
                        1000 * (e - a.get_potential_energy()) / len(a)
                    ),
                    force_meV_A=float(np.sqrt(np.mean(delta**2))),
                    worst_meV_A=float(abs(delta).max()),
                    **extra,
                )
            )
        return rows
