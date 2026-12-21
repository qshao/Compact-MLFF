"""Label-free ASE calculators for the fixed MgCl2 expert study."""

import torch
from ase.calculators.calculator import Calculator, all_changes

from compact_mlff.study.storage import read, sha256

from ..adaptive.model import direct_models
from ..auto_physics import cores
from ..experts.cache import ex, inputs, ionic_response
from .cache import kernel


class SwitchedHybrid(Calculator):
    implemented_properties = ("energy", "forces")

    def __init__(self, path, **kwargs):
        super().__init__(**kwargs)
        b = read(path)
        self.mode = b["mode"]
        self.fit = b["fit"]
        self.extra = b["extra"]
        if (
            b["kernel"] != sha256(kernel.__file__)
            or b["stationary"] != sha256(ex.__file__)
            or b["solver"] != sha256(ionic_response.__file__)
            or self.fit["system"] != "mgcl2"
            or self.mode not in ("short", "guarded", "adaptive", "dense")
            or len(self.extra) != (9 if self.mode in ("short", "guarded") else 41)
        ):
            raise ValueError("Incompatible expert")

    def calculate(
        self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
    ):
        super().calculate(atoms, properties, system_changes)
        g, base = inputs(self.atoms)
        x, c, z, i, j, _ = g
        model, extra = direct_models()
        f, _, _, r = model.local(*g)
        local = torch.cat([f, extra.local(*g)[0][42:]])
        fit = self.fit
        e = (
            local @ x.new_tensor(fit["weights"])
            + cores(g, model, [fit["decay"]]) @ x.new_tensor(fit["amplitudes"])
            + model.electro(x, c, z, i, j, r, model.formal[z])
        )
        core, damp, features, short, gate = kernel.local(g, self.mode)
        correction, *_ = ex.stationary(base, damp, torch.zeros_like(damp))
        e = e + core + correction + features @ x.new_tensor(self.extra)
        self.gate = gate.detach().numpy()
        self.short = short.detach().numpy()
        force = -torch.autograd.grad(e, x)[0]
        self.results = {
            "energy": e.item() + len(x) * fit["offset"],
            "forces": force.numpy(),
        }
