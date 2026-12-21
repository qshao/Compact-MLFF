"""Device-aware FP64 ASE inference with CPU neighbor construction."""

from copy import deepcopy

import torch
from ase.calculators.calculator import Calculator, all_changes
from ion_model import graph
from polarization import Induction

from ..adaptive.model import direct_models
from ..auto_physics import cores
from ..salts_v2 import ALPHA, MG
from ..switched.model import SwitchedHybrid, ex, ionic_response, kernel


class DeviceHybrid(SwitchedHybrid):
    def __init__(self, path, device="cuda", **kwargs):
        super().__init__(path, **kwargs)
        self.device = torch.device(device)
        self.primary, self.secondary = (
            deepcopy(m).to(self.device) for m in direct_models()
        )
        self.params = [
            torch.as_tensor(v, dtype=torch.float64, device=self.device)
            for v in (self.fit["weights"], self.fit["amplitudes"], self.extra, ALPHA)
        ]

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        Calculator.calculate(self, atoms, properties, system_changes)
        g = graph(self.atoms, MG, device=self.device)
        x, c, z, i, j, _ = g
        x.requires_grad_()
        w, amp, coef, alpha = self.params
        m = self.primary
        q = m.formal[z]
        solver = Induction(c, limit=10)
        base = ionic_response.Response(
            x, q, z, alpha[z], solver.k, solver.weights, solver.self_field
        )
        f, _, _, r = m.local(*g)
        local = torch.cat([f, self.secondary.local(*g)[0][42:]])
        core, damp, features, short, gate = kernel.local(g, self.mode)
        response, *_ = ex.stationary(base, damp, torch.zeros_like(damp))
        e = (
            local @ w
            + cores(g, m, [self.fit["decay"]]) @ amp
            + m.electro(x, c, z, i, j, r, q)
            + core
            + response
            + features @ coef
        )
        force = -torch.autograd.grad(e, x)[0]
        if (
            force.device != w.device
            or not torch.isfinite(force).all()
            or not torch.isfinite(e)
        ):
            raise ValueError("Invalid prediction")
        self.gate = gate.detach().cpu().numpy()
        self.short = short.detach().cpu().numpy()
        self.results = {
            "energy": e.item() + len(x) * self.fit["offset"],
            "forces": force.cpu().numpy(),
        }
