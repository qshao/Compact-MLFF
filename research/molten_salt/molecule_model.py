"""Fixed-connectivity molecular energy basis with shared atom types and PME."""

from itertools import combinations

import numpy as np
import torch
from ase.neighborlist import neighbor_list

from ion_model import Ionic, smooth

ELEMENTS = (1, 5, 6, 7, 8, 9, 16, 17)
N = len(ELEMENTS)
PAIR_COUNT = N * (N + 1) // 2
WIDTH = PAIR_COUNT * 12 + N * 12
TOTAL = WIDTH + PAIR_COUNT * 3 + N * 4


def pair_index(i, j):
    p, q = torch.minimum(i, j), torch.maximum(i, j)
    return p * N - p * (p - 1) // 2 + q - p


class Molecular:
    """Geometry-dependent energy with fixed per-fragment charge sums."""

    def __init__(self, a, meta):
        self.z = torch.tensor([ELEMENTS.index(k) for k in a.numbers])
        f = torch.tensor(a.arrays["fragment"], dtype=torch.long)
        q = torch.tensor(meta["formal_fragment_charges"], dtype=torch.double)
        if len(f) != meta["atoms"] or q.sum() != 0 or f.max() + 1 != len(q):
            raise ValueError("Fragment charges")
        self.f = f
        # A deliberately simple baseline. Distribute charge over heavy atoms only.
        heavy = (self.z != 0).double()
        counts = torch.zeros_like(q).index_add(0, f, heavy)
        if torch.any(counts < 1):
            raise ValueError("No heavy atoms")
        self.charge = heavy * q[f] / counts[f]
        self.kernel = Ionic()
        self.cutoff = 5.2
        self.bonds = torch.tensor(meta["bonds"], dtype=torch.long).T
        adj = [[] for _ in f]
        for i, j in meta["bonds"]:
            if f[i] != f[j]:
                raise ValueError("Interfragment bond")
            adj[i].append(j)
            adj[j].append(i)
        self.angles = (
            torch.tensor(
                [(i, j, k) for j, nb in enumerate(adj) for i, k in combinations(nb, 2)],
                dtype=torch.long,
            )
            .reshape(-1, 3)
            .T
        )
        self.neighbors = torch.tensor([len(a) for a in adj])
        self.covalent = torch.tensor(
            [0.31, 0.84, 0.76, 0.71, 0.66, 0.57, 1.05, 1.02], dtype=torch.double
        )
        self.centers = torch.tensor(
            [0.85, 1.0, 1.15, 1.3, 1.45, 1.6, 1.85, 2.2, 2.65, 3.1, 3.65, 4.35],
            dtype=torch.double,
        )
        self.shells = torch.tensor([1.05, 1.47, 2.0, 2.9], dtype=torch.double)
        self.w = torch.zeros(TOTAL, dtype=torch.double)

    def graph(self, a):
        if (
            not np.array_equal(a.numbers, np.array(ELEMENTS)[self.z.numpy()])
            or not a.pbc.all()
            or not np.array_equal(a.arrays["fragment"], self.f.numpy())
        ):
            raise ValueError("Changed topology")
        i, j, s, d = neighbor_list("ijSd", a, self.cutoff)
        if d.min() < 0.55:
            raise ValueError("Collision")
        return tuple(
            torch.as_tensor(t, dtype=k)
            for t, k in [
                (a.positions, torch.double),
                (a.cell.array, torch.double),
                (i, torch.long),
                (j, torch.long),
                (s, torch.double),
            ]
        )

    def columns(self, x, c, i, j, s):
        z = self.z
        v = x[j] - x[i] + s @ c
        r = v.norm(dim=1)
        taper = smooth(r, 4.0, self.cutoff)
        weights = (
            torch.exp(
                -(
                    (
                        (r[:, None] - self.centers)
                        / (0.15 + 0.22 * (self.centers - 1.5).clamp_min(0))
                    )
                    ** 2
                )
            )
            * taper[:, None]
        )
        radial = (
            x.new_zeros((PAIR_COUNT, 12)).index_add(0, pair_index(z[i], z[j]), weights)
            * 0.5
        )
        # Central species moments using four short and intermediate shells.
        centers = self.shells
        w = (
            torch.exp(-(((r[:, None] - centers) / (0.24 * centers)) ** 2))
            * taper[:, None]
        )
        u = v / r[:, None]
        m = x.new_zeros((len(x), 4, 3)).index_add(0, i, w[:, :, None] * u[:, None])
        cn = x.new_zeros((len(x), 4)).index_add(0, i, w)
        hetero = x.new_zeros((len(x), 4)).index_add(
            0, i, w * ((z[j] >= 3) & (z[j] != 6))[:, None]
        )
        moments = x.new_zeros((N, 12)).index_add(
            0, z, torch.cat([m.square().sum(2), cn.square(), hetero * cn], 1)
        )
        # Fixed bonds use the nearest periodic image, well inside half the cell.
        inv = self.fixed_inverse if hasattr(self, "fixed_inverse") else c.inverse()

        def vec(a, b):
            d = x[a] - x[b]
            return d - (d @ inv).round() @ c

        p, q = self.bonds
        dr = vec(p, q).norm(dim=1) - self.covalent[z[p]] - self.covalent[z[q]]
        bond = x.new_zeros((PAIR_COUNT, 3)).index_add(
            0, pair_index(z[p], z[q]), torch.stack([dr, dr**2, dr**3], 1)
        )
        p, q, t = self.angles
        a, b = vec(p, q), vec(t, q)
        cosine = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
        fn = torch.stack([cosine, cosine**2], 1)
        angles = x.new_zeros((2 * N, 2)).index_add(
            0, 2 * z[q] + (self.neighbors[q] >= 4).long(), fn
        )
        core = (
            0.5
            * (
                torch.exp(8 * (self.covalent[z[i]] + self.covalent[z[j]] - r - 0.2))
                * taper
            ).sum()
        )
        electro = self.kernel.electro(x, c, z, i, j, r, self.charge)
        return torch.cat(
            [a.flatten() for a in (radial, moments, bond, angles)]
        ), core + electro

    def predict(self, a):
        x, *g = self.graph(a)
        x = x.detach().requires_grad_()
        phi, b = self.columns(x, *g)
        e = phi @ self.w + b
        return float(e.detach()), -torch.autograd.grad(e, x)[0].numpy()

    def design(self, a):
        x, *g = self.graph(a)
        x = x.detach().requires_grad_()
        phi, b = self.columns(x, *g)
        active = phi.detach() != 0
        # Avoid skipping columns at a stationary value with nonzero derivative.
        active[WIDTH:] = True
        active[PAIR_COUNT * 12 : WIDTH] = True
        active[: PAIR_COUNT * 12] = (
            active[: PAIR_COUNT * 12].reshape(-1, 12).any(1).repeat_interleave(12)
        )
        idx = torch.where(active)[0]
        mat = np.zeros((x.numel() + 1, TOTAL + 1))
        mat[0, :-1] = phi.detach().numpy()
        mat[0, -1] = float(b.detach())
        mat[1:, -1] = -torch.autograd.grad(b, x, retain_graph=True)[0].flatten().numpy()
        for batch in idx.split(8):
            jac = torch.autograd.grad(
                phi[batch],
                x,
                torch.eye(len(batch), dtype=x.dtype),
                is_grads_batched=True,
                retain_graph=True,
            )[0]
            mat[1:, batch.numpy()] = -jac.flatten(1).T.numpy()
        return mat
