"""Offline development observables and one-dimensional distance umbrellas."""

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.geometry import find_mic
from scipy.special import logsumexp

from ..physics.water import infer_molecules
from .probes import water_observations


class Umbrella(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, base, i, j, center, k):
        super().__init__()
        if i == j or min(i, j) < 0 or not 0 < center < np.inf or not 0 < k < np.inf:
            raise ValueError("Invalid umbrella")
        self.base, self.i, self.j, self.center, self.k = base, i, j, center, k

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        a.calc = self.base
        d = a.get_distance(self.i, self.j, mic=True, vector=True)
        r = np.linalg.norm(d)
        if r < 1e-8:
            raise ValueError("Undefined distance gradient")
        forces = a.get_forces(apply_constraint=False)
        gradient = self.k * (r - self.center) * d / r
        forces[self.i] += gradient
        forces[self.j] -= gradient
        self.results = dict(
            energy=a.get_potential_energy(apply_constraint=False)
            + 0.5 * self.k * (r - self.center) ** 2,
            forces=forces,
        )


def wham(samples, centers, k, temperature, bins=60):
    """Histogram WHAM on the distance coordinate, without radial Jacobian correction."""
    if (
        len(samples) != len(centers)
        or len(samples) < 2
        or any(not len(s) for s in samples)
        or not 0 < temperature < np.inf
        or not 0 < k < np.inf
        or bins < 2
    ):
        raise ValueError("Invalid windows")
    data = np.concatenate(samples)
    if (
        data.ndim != 1
        or not np.isfinite(data).all()
        or data.min() < 0
        or np.ptp(data) == 0
    ):
        raise ValueError("Invalid distances")
    edges = np.linspace(data.min(), data.max(), bins + 1)
    hist = np.array([np.histogram(s, edges)[0] for s in samples])
    seen = {0}
    for _ in samples:
        seen.update(np.where((hist[:, hist[list(seen)].sum(0) > 0] > 0).any(1))[0])
    if len(seen) != len(samples):
        raise ValueError("Disconnected window overlap")
    counts = hist.sum(0)
    keep = counts > 0
    x = ((edges[1:] + edges[:-1]) / 2)[keep]
    kt = units.kB * temperature
    bias = 0.5 * k * (np.asarray(centers)[:, None] - x) ** 2 / kt
    offsets = np.zeros(len(samples))
    for _ in range(10000):
        p = np.log(counts[keep]) - logsumexp(
            (np.log(hist.sum(1)) + offsets)[:, None] - bias, axis=0
        )
        p -= logsumexp(p)
        updated = -logsumexp(p - bias, axis=1)
        if abs(updated - offsets).max() < 1e-10:
            return dict(
                distance_A=x.tolist(),
                pmf_eV=((p.max() - p) * kt).tolist(),
                counts=counts[keep].tolist(),
            )
        offsets = updated
    raise ValueError("WHAM failed to converge")


def water(frames, spacing_fs, limits=None):
    if len(frames) < 4 or not 0 < spacing_fs < np.inf:
        raise ValueError("Need four equally spaced water frames")
    first = frames[0]
    topology = infer_molecules(first)
    if len(topology) < 2:
        raise ValueError("Need multiple molecules")
    oxygen = np.array([row[0] for row in topology])
    n = len(oxygen)
    radius = min(
        0.5 / np.linalg.norm(a.cell.reciprocal(), axis=1).max() for a in frames
    )
    if radius < 3.5:
        raise ValueError("Cell too small for oxygen coordination")
    bins = np.linspace(0, radius, 81)
    shells = 4 * np.pi * np.diff(bins**3) / 3
    rdfs = []
    coordination = []
    densities = []
    unwrapped = []
    last = first.get_scaled_positions()
    pos = first.positions.copy()
    for a in frames:
        if (
            not np.array_equal(a.numbers, first.numbers)
            or infer_molecules(a) != topology
        ):
            raise ValueError("Water topology changed")
        now = a.get_scaled_positions()
        pos = pos + find_mic((now - last) @ a.cell, a.cell, pbc=True)[0]
        last = now
        b = a.copy()
        b.positions = pos
        unwrapped.append(b)
        d = a[oxygen].get_all_distances(mic=True)[np.triu_indices(n, 1)]
        rdfs.append(
            np.histogram(d, bins)[0] * 2 * a.get_volume() / (n * (n - 1) * shells)
        )
        coordination.append(2 * np.sum(d < 3.5) / n)
        densities.append(a.get_masses().sum() * units._amu * 1e27 / a.get_volume())
    bonds = water_observations(first, frames, topology)["mean_donated_bonds"]
    xyz = np.stack([b.positions[oxygen] for b in unwrapped])
    xyz -= xyz.mean(1, keepdims=True)
    msd = [0.0] + [
        float(np.mean(np.sum((xyz[j:] - xyz[:-j]) ** 2, axis=2)))
        for j in range(1, len(xyz) // 2 + 1)
    ]
    times = np.arange(len(msd)) * spacing_fs / 1000
    result = dict(
        density_g_ml=float(np.mean(densities)),
        coordination=float(np.mean(coordination)),
        donated_bonds=bonds,
    )
    checks = {}
    for k, (lo, hi) in (limits or {}).items():
        if k not in result or not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("Invalid property range")
        checks[k] = bool(lo <= result[k] <= hi)
    result.update(
        checks=checks,
        application_validated=False,
        oxygen_msd_A2=msd,
        lag_ps=times.tolist(),
        apparent_D_A2_ps=float(np.polyfit(times[1:], msd[1:], 1)[0] / 6),
        rdf_r_A=((bins[1:] + bins[:-1]) / 2).tolist(),
        rdf_OO=np.mean(rdfs, 0).tolist(),
    )
    if all(a.has("momenta") for a in frames):
        v = np.stack([a.get_velocities() for a in frames])
        result.update(
            frequency_THz=np.fft.rfftfreq(len(v), spacing_fs / 1000).tolist(),
            velocity_power=np.mean(
                abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2, axis=(1, 2)
            ).tolist(),
        )
    return result
