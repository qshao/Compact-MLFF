"""Differentiable shell routing in small periodic ionic cells."""

from dataclasses import dataclass

import torch

from .benefit import Switch


def taper(distance, inner, outer):
    t = ((outer - distance) / (outer - inner)).clamp(0, 1)
    return (t**3 * (10 - 15 * t + 6 * t.square())).clamp(max=1)


def shells(g):
    """One row per species-zero center. Require a unique periodic image within 4.5 Å."""
    x, c, z, i, j, s = g
    if 2 * 4.5 * torch.linalg.inv(c).norm(dim=0).max() >= 1:
        raise ValueError("Cell too small for neighborhood analysis")
    centers = torch.where(z == 0)[0]
    if not len(centers):
        raise ValueError("No centers")
    use = z[i] == 0
    i, j, s = i[use], j[use], s[use]
    index = (z == 0).long().cumsum(0) - 1
    d = (x[j] - x[i] + s @ c).norm(dim=1)
    identity = (centers[:, None] == torch.arange(len(z), device=z.device)).to(x)

    def spread(inner, outer):
        return identity.index_put(
            (index[i], j), taper(d, inner, outer), accumulate=True
        )

    return centers, spread(2.6, 3.6), spread(3.6, 4.5)


def descriptors(features, centers, shell):
    return torch.cat(
        [
            features[centers],
            (shell @ features) / shell.sum(1, keepdim=True),
            shell.sum(1, keepdim=True),
        ],
        1,
    )


def center_scores(design, reg):
    return design @ design.new_tensor(reg["coef"]) + reg["bias"]


def shared_gate(shell, score, route):
    center = Switch(score, route["threshold"], route["width"]).weights(score)
    return 1 - (1 - center[:, None] * shell).prod(0)


@dataclass(frozen=True)
class Gate:
    values: torch.Tensor
    hardness: float = 8.0

    def weights(self, unused):
        if (
            self.values.shape != unused.shape
            or not self.values.isfinite().all()
            or (self.values < 0).any()
            or (self.values > 1).any()
        ):
            raise ValueError("Invalid shell weights")
        return self.values


def correction(model, gate):
    energy, _, _, _, _ = model.solve(Gate(gate))
    return energy - model.base
