"""Fixed graph equivalent of the modular potential, including any Verlet skin."""

import torch
from ion_model import smooth

from compact_mlff.physics import like_repulsion, repulsion, switched
from compact_mlff.physics.ionic_response import COULOMB


def extra_moments(x, z, i, r, u, shell, cn):
    delta = cn - (5.0 - 2.5 * z.to(x))

    def pool(v):
        return x.new_zeros((len(x), *v.shape[1:])).index_add(0, i, v)

    parts = []
    for weight in (shell, shell * torch.exp(-4 * (r - 2.25).square())):
        a = weight[:, None] * u
        b = a[:, :, None] * u[:, None, :]
        m = pool(a)
        Q = pool(b)
        T = pool(b[:, :, :, None] * u[:, None, None, :])
        v = m.square().sum(1)
        quad = Q.square().sum((1, 2))
        octu = T.square().sum((1, 2, 3))
        mixed = ((Q @ m[:, :, None]).squeeze(-1) * m).sum(1)
        basis = torch.stack(
            [
                octu,
                delta * octu,
                delta * v,
                delta * quad,
                mixed,
                v.square(),
                quad.square(),
                delta**3,
            ],
            1,
        )
        parts.append(x.new_zeros((2, 8)).index_add(0, z, basis).flatten())
    return torch.cat(parts)


class Local:
    def __init__(self, calc, z):
        self.calc = calc
        self.z = z
        w = calc.params[0]
        self.knots = w.new_tensor(repulsion.KNOTS)
        self.like_knots = w.new_tensor(like_repulsion.KNOTS)
        self.low = w.new_tensor([3.0, 1.0])[z]
        self.high = w.new_tensor([7.0, 4.0])[z]
        self.q = calc.primary.formal[z]
        if calc.mode not in ("dense", "environment"):
            raise ValueError("Unexpected radial mode")

    def evaluate(self, x, c, i, j, s):
        calc = self.calc
        z = self.z
        w, amp, _, angles, coef = calc.params
        f, _, _, r = calc.primary.local(x, c, z, i, j, s)
        features = torch.cat([f, calc.secondary.local(x, c, z, i, j, s)[0][42:]])
        same = z[i] == z[j]
        shell = smooth(r, 2.6, 3.6) * (~same)
        cn = x.new_zeros(len(x)).index_add(0, i, shell)
        high = 1 - smooth(cn, self.low, self.high)
        a, b = high[i], high[j]
        overlap = x.new_zeros(len(x)).index_add(0, i, smooth(r, 2.05, 2.65) * (~same))
        damp = 0.08 * overlap / (1 + overlap)
        mixed = (z[i] == 0) & (~same)
        env = torch.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], 1)
        power = (self.knots - r[:, None]).clamp_min(0).pow(3) * mixed[:, None]
        energy = features @ w + (power.T @ env).flatten() @ coef
        if calc.has_like:
            other = torch.stack([env[:, 0], env[:, 1] + env[:, 2], env[:, 3]], 1)
            for k in (0, 1):
                keep = same & (z[i] == k)
                like = (self.like_knots[k] - r[:, None]).clamp_min(0).pow(3) * keep[
                    :, None
                ]
                energy = energy + 0.5 * ((like.T @ other).flatten() @ calc.like[k])
        if calc.mode == "dense":
            u = (x[j] - x[i] + s @ c) / r[:, None]
            energy = energy + extra_moments(x, z, i, r, u, shell, cn) @ angles
        radius = calc.primary.radii[z]
        exp = torch.exp(calc.fit["decay"] * (radius[i] + radius[j] - 0.25 - r))
        core = exp * smooth(r, 3.4, 4.5) * amp[z[i] + z[j]] + switched.guard(r) * same
        real = self.q[i] * self.q[j] * torch.erfc(r / 2**0.5) * smooth(r, 4.8, 5.8) / r
        energy = energy + 0.5 * (core + COULOMB * real).sum()
        return energy, damp, r.amin()
