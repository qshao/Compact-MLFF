"""ASE calculator for fixed radial inference. FP64 CPU, CUDA or fused CUDA."""

from copy import deepcopy

import torch
from ase.calculators.calculator import Calculator, all_changes
from ion_model import graph
from polarization import Induction

from compact_mlff.study.storage import read, sha256

from ..perturb.device import ALPHA, MG, cores, direct_models, ex, ionic_response, kernel
from .design import radial


class RadialHybrid(Calculator):
    implemented_properties = ("energy", "forces")

    def __init__(self, path, device="cpu", fused=False, **kwargs):
        super().__init__(**kwargs)
        bundle = read(path)
        self.device = torch.device(device)
        self.fused = fused
        self.mode = bundle["radial_mode"]
        self.fit = bundle["fit"]
        self.primary, self.secondary = (
            deepcopy(m).to(self.device) for m in direct_models()
        )
        if (
            bundle["mode"] != "radial"
            or self.fit["system"] != "mgcl2"
            or self.fit["mode"] != "formal"
            or (fused and self.device.type != "cuda")
            or len(bundle["extra"]) != (32 if self.mode == "dense" else 0)
            or any(
                bundle[k] != sha256(mod.__file__)
                for k, mod in [
                    ("kernel", kernel),
                    ("solver", ionic_response),
                    ("stationary", ex),
                    ("radial_kernel", radial),
                ]
            )
        ):
            raise ValueError("Incompatible radial model or device")
        self.params = [
            torch.tensor(v, device=self.device, dtype=torch.double)
            for v in (
                self.fit["weights"],
                self.fit["amplitudes"],
                ALPHA,
                bundle["extra"],
                bundle["radial"],
            )
        ]
        radial.validate(self.params[-1], self.mode)

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        Calculator.calculate(self, atoms, properties, system_changes)
        g = graph(self.atoms, MG, device=self.device)
        x, c, z, i, j, _ = g
        x.requires_grad_()
        w, amp, alpha, angles, coef = self.params
        m = self.primary
        q = m.formal[z]
        solver = Induction(c, limit=10)
        base = ionic_response.Response(
            x, q, z, alpha[z], solver.k, solver.weights, solver.self_field
        )
        f, _, _, r = m.local(*g)
        local = torch.cat([f, self.secondary.local(*g)[0][42:]])
        if self.mode == "dense":
            core, damp, features, *_ = kernel.local(g, "dense")
            core = core + features[9:] @ angles
        else:
            same = z[i] == z[j]
            core = kernel.guard(r[same]).sum() / 2
            overlap = x.new_zeros(len(x)).index_add(
                0, i, ex.cutoff(r, 2.05, 2.65) * (~same)
            )
            damp = 0.08 * overlap / (1 + overlap)
        response = ex.stationary(base, damp, torch.zeros_like(damp))[0]
        e = (
            local @ w
            + cores(g, m, [self.fit["decay"]]) @ amp
            + m.electro(x, c, z, i, j, r, q)
            + core
            + response
            + radial.energy(g, coef, self.mode, fused=self.fused)
        )
        force = -torch.autograd.grad(e, x)[0]
        if not torch.isfinite(force).all() or not torch.isfinite(e):
            raise ValueError("Invalid prediction")
        self.results = {
            "energy": e.item() + len(x) * self.fit["offset"],
            "forces": force.cpu().numpy(),
        }
