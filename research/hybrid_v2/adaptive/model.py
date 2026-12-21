"""Reusable small-cell ASE hybrid, with a single graph and an optional adaptive solve."""

from copy import deepcopy
from functools import lru_cache

import torch
from ase.calculators.calculator import Calculator, all_changes
from ion_model import graph
from polarization import Induction
from torchpme import EwaldCalculator, InversePowerLawPotential

from compact_mlff.physics.adaptive_response import AdaptiveResponse, Policy
from compact_mlff.physics.ionic_response import Response
from compact_mlff.study.storage import read, sha256

from ..auto_physics import cores, models
from ..salts_v2 import induce
from .cache import ALPHA, MG, adaptive_response


@lru_cache
def direct_models():
    primary, extra = models("mgcl2")
    model = deepcopy(primary)
    model.coulomb = EwaldCalculator(
        InversePowerLawPotential(1, smearing=1.0), lr_wavelength=1.0
    ).double()
    return model, extra


def predict(a, fit, mode, policy=None):
    model, extra = direct_models()
    g = graph(a, MG)
    x, c, z, i, j, _ = g
    x.requires_grad_()
    f, _, _, r = model.local(*g)
    local = torch.cat([f, extra.local(*g)[0][42:]])
    q = model.formal[z]
    base = (
        local @ x.new_tensor(fit["weights"])
        + cores(g, model, [fit["decay"]]) @ x.new_tensor(fit["amplitudes"])
        + model.electro(x, c, z, i, j, r, q)
    )
    solver = Induction(c, limit=10)
    gate = None
    if mode == "three":
        correction = induce(solver, x, z, 3)
    else:
        inputs = (
            x,
            q,
            z,
            x.new_tensor(ALPHA)[z],
            solver.k,
            solver.weights,
            solver.self_field,
        )
        if mode == "learned" and callable(policy):
            correction, gate = policy(AdaptiveResponse(*inputs), g)
        elif mode == "coupled8":
            correction = Response(*inputs).solve(hardness=8.0)[0]
        elif mode in ("sparse", "medium", "light") and isinstance(policy, Policy):
            correction, _, _, gate, _ = AdaptiveResponse(*inputs).solve(
                policy, uniform=0 if mode == "light" else None
            )
        else:
            raise ValueError("Missing policy or unsupported model")
    energy = base + correction
    force = -torch.autograd.grad(energy, x)[0]
    return (
        energy.item() + len(a) * fit["offset"],
        force.numpy(),
        None if gate is None else gate.detach().numpy(),
    )


class AdaptiveHybrid(Calculator):
    """Load one of the fitted MgCl2 research models. Units are eV and Å."""

    implemented_properties = ("energy", "forces")

    def __init__(self, path, **kwargs):
        super().__init__(**kwargs)
        bundle = read(path)
        if (
            bundle["kernel"] != sha256(adaptive_response.__file__)
            or bundle["fit"]["system"] != "mgcl2"
            or bundle["fit"]["mode"] != "formal"
            or bundle["mode"] not in ("light", "sparse", "medium")
        ):
            raise ValueError("Incompatible adaptive model")
        self.fit = bundle["fit"]
        self.mode = bundle["mode"]
        self.policy = Policy(**bundle["policy"])
        self.gate = None

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        e, f, self.gate = predict(self.atoms, self.fit, self.mode, self.policy)
        self.results = {"energy": e, "forces": f}
