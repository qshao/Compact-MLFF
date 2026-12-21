"""Experimental small-cell FP64 ASE inference, independent of research scripts."""

from math import pi, sqrt

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from compact_mlff.study.storage import read, sha256
from . import (
    ionic_basis,
    ionic_experts,
    ionic_response,
    like_repulsion,
    repulsion,
    switched,
)
from .shared_ewald import ResponsePlan, SharedEwald


def _validate_state(atoms):
    if (
        any(atoms.info.get(k, 0) != 0 for k in ("charge", "total_charge_e", "spin"))
        or atoms.get_initial_magnetic_moments().any()
        or not np.isclose(atoms.get_initial_charges().sum(), 0.0, atol=1e-10)
    ):
        raise ValueError("Charged or magnetic states are outside the MgCl2 pilot")


def _plan(c, z):
    ids = torch.arange(-10, 11, dtype=c.dtype, device=c.device)
    grid = torch.cartesian_prod(ids, ids, ids)
    k = 2 * pi * grid[SharedEwald.half(grid)] @ c.inverse().T
    sigma = 1.1
    k2 = k.square().sum(1)
    weights = 8 * pi * torch.exp(-0.5 * sigma**2 * k2) / (c.det() * k2)
    q = c.new_tensor([2.0, -1.0])[z]
    alpha = c.new_tensor([0.08, 2.0])[z]
    return ResponsePlan(c, q, z, alpha, k, weights, sqrt(2 / pi) / (3 * sigma**3))


def _load(path, device):
    bundle = read(path)
    fit = bundle["fit"]
    mode = bundle["radial_mode"]
    kernels = {
        "kernel": switched,
        "stationary": ionic_experts,
        "solver": ionic_response,
        "like_kernel": like_repulsion,
        "radial_kernel": repulsion,
    }
    if (
        bundle["mode"] != "revisit"
        or fit["system"] != "mgcl2"
        or fit["mode"] != "formal"
        or fit["width"] != 702
        or fit["decay"] not in (6.0, 7.0, 8.0)
        or any(
            bundle[key] != sha256(module.__file__) for key, module in kernels.items()
        )
    ):
        raise ValueError("Incompatible MgCl2 fit or physics kernels")

    def tensor(values, shape):
        t = torch.tensor(values, dtype=torch.double, device=device)
        if t.shape != shape or not t.isfinite().all():
            raise ValueError("Invalid MgCl2 coefficient array")
        return t

    like = tensor(bundle["like"], (2, 9))
    like_repulsion.validate(like)
    radial = tensor(bundle["radial"], (repulsion.WIDTH.get(mode, -1),))
    repulsion.validate(radial, mode)
    return (
        mode,
        fit["decay"],
        float(tensor(fit["offset"], ())),
        tensor(fit["weights"], (702,)),
        tensor(fit["amplitudes"], (3,)),
        tensor(bundle["extra"], (32 if mode == "dense" else 0,)),
        like,
        radial,
    )


class MgCl2Calculator(Calculator):
    """Evaluate a frozen small-cell pilot bundle. No stress or training labels required."""

    implemented_properties = ("energy", "forces")

    def __init__(self, path, device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.device = torch.device(device)
        self.params = _load(path, self.device)
        self._key = None

    def check_state(self, atoms, tol=1e-15):
        # ASE does not include arbitrary info fields in its cache identity.
        _validate_state(atoms)
        return super().check_state(atoms, tol)

    def _energy(self, g):
        x, c, z, i, j, _ = g
        mode, decay, offset, w, amp, angles, like, radial = self.params
        local, cores, r = ionic_basis.local(g, decay)
        base, reciprocal = self._response.evaluate(x)
        q = self._response.q
        real = (
            q[i] * q[j] * torch.erfc(r / 2**0.5) * ionic_experts.cutoff(r, 4.8, 5.8) / r
        ).sum() / 2
        if mode == "dense":
            core, damp, features, *_ = switched.local(g, "dense")
            core = core + features[9:] @ angles
        else:
            same = z[i] == z[j]
            core = switched.guard(r[same]).sum() / 2
            overlap = x.new_zeros(len(x)).index_add(
                0, i, ionic_experts.cutoff(r, 2.05, 2.65) * (~same)
            )
            damp = 0.08 * overlap / (1 + overlap)
        response = ionic_experts.stationary(base, damp, torch.zeros_like(damp))[0]
        energy = (
            local @ w
            + cores @ amp
            + reciprocal
            + ionic_response.COULOMB * real
            + core
            + (like_repulsion.features(g) * like).sum()
            + response
            + repulsion.energy(g, radial, mode)
        )
        return energy + offset * len(x)

    @torch.enable_grad()
    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        self.results = {}
        _validate_state(self.atoms)
        g = ionic_basis.graph(self.atoms, self.device)
        key = (self.atoms.cell.array.tobytes(), self.atoms.numbers.tobytes())
        if key != self._key:
            self._response = _plan(g[1], g[2])
            self._key = key
        energy = self._energy(g)
        force = -torch.autograd.grad(energy, g[0])[0]
        if not force.isfinite().all() or not energy.isfinite():
            raise ValueError("Nonfinite MgCl2 prediction")
        self.results = {"energy": energy.item(), "forces": force.cpu().numpy()}
