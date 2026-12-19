"""Fixed-geometry FP64 operators. Edges are directed from i to j."""

from dataclasses import dataclass

import torch


def periodic_edges(x, cell, cutoff, backend="torch"):
    """Build a full directed minimum-image list on device for orthorhombic cells.

    Short fixed cells need multiple images and should use the ASE graph adapter.
    This quadratic implementation targets small boxes.
    """
    if (
        x.ndim != 2
        or not 0 < len(x) <= 4096
        or x.requires_grad
        or cell.requires_grad
        or x.shape[1] != 3
        or cell.shape != (3, 3)
        or x.device != cell.device
        or x.dtype != torch.float64
        or cell.dtype != x.dtype
    ):
        raise ValueError("Use FP64 coordinates and a matching row-vector cell")
    length = cell.diag()
    if (
        not torch.equal(cell, torch.diag(length))
        or not 0 < cutoff < float(length.min()) * 0.5
        or not torch.isfinite(x).all()
        or not torch.isfinite(cell).all()
    ):
        raise ValueError(
            "Require finite orthorhombic geometry with cutoff below half the shortest side"
        )
    if backend == "cuda":
        from .native import launch

        n = len(x)
        dense = x.new_empty(n, n, 3)
        status = x.new_empty(n, n, dtype=torch.uint8)
        launch(
            "pairs", (n, cutoff), 0, x.contiguous(), length.contiguous(), dense, status
        )
        if (status == 2).any():
            raise ValueError("Invalid contact")
        i, j = status.nonzero(as_tuple=True)
        return i.contiguous(), j.contiguous(), dense[i, j]
    if backend != "torch":
        raise ValueError("Unknown neighbor backend")
    i, j = torch.triu_indices(len(x), len(x), 1, device=x.device)
    v = x[j] - x[i]
    v = v - length * torch.round(v / length)
    d2 = v.square().sum(1)
    if (d2 < 0.35**2).any():
        raise ValueError("Invalid contact")
    mask = d2 < cutoff**2
    i, j, v = i[mask], j[mask], v[mask]
    return torch.cat((i, j)), torch.cat((j, i)), torch.cat((v, -v))


def reduce_sum(x, index, n):
    return x.new_zeros((n, *x.shape[1:])).index_add(0, index, x)


def basis(r, centers, cutoff):
    """Gaussian expansion with cosine envelope and its radial derivative."""
    scale = (len(centers) - 1) / cutoff
    dr = r[:, None] - centers
    g = torch.exp(-0.5 * (scale * dr) ** 2)
    phase = (r[:, None] / cutoff).clamp(max=1) * torch.pi
    phi = 0.5 * g * (1 + phase.cos())
    derivative = -dr * scale**2 * phi - (0.5 * torch.pi / cutoff) * g * phase.sin() * (
        r[:, None] < cutoff
    )
    return phi, derivative


def reference(v, index, centers, cutoff, pair, grid, outer, core, angular):
    """Return descriptor, sparse edge Jacobian, message weights and prior."""
    r = v.norm(dim=1)
    u = v / r[:, None]
    i, j, z = index
    slot = i * len(pair) + z[j]
    count = len(z) * len(pair)
    phi, der = basis(r, centers, cutoff)
    total = reduce_sum(phi, slot, count)
    features = [total.log1p()]
    jac = [(der / (1 + total[slot]))[:, :, None] * u[:, None, :]]
    if angular:
        vec = reduce_sum(phi[:, :, None] * u[:, None, :], slot, count)
        norm = vec.square().sum(2)
        features.append(norm.log1p())
        projection = (vec[slot] * u[:, None, :]).sum(2)
        tangent = vec[slot] - projection[:, :, None] * u[:, None, :]
        jac.append(
            2
            * (
                projection[:, :, None] * der[:, :, None] * u[:, None, :]
                + tangent * (phi / r[:, None])[:, :, None]
            )
            / (1 + norm[slot])[:, :, None]
        )
    base, db = basis(r, grid, outer)
    coeff = 0.5 * pair[z[i], z[j]]
    energy = (base * coeff).sum(1)
    slope = (db * coeff).sum(1)
    if core:
        overlap = (0.75 - r).relu()
        energy = energy + 10 * overlap**4
        slope = slope - 40 * overlap**3
    return (
        torch.cat(features, 1),
        torch.cat(jac, 1),
        phi.sum(1),
        der.sum(1)[:, None] * u,
        energy,
        slope[:, None] * u,
    )


@dataclass(frozen=True)
class Batch:
    i: torch.Tensor
    j: torch.Tensor
    z: torch.Tensor
    v: torch.Tensor
    node: torch.Tensor
    edge: torch.Tensor
    sizes: tuple
    volumes: torch.Tensor | None
    energy: torch.Tensor
    forces: torch.Tensor

    @classmethod
    def pack(cls, graphs):
        if not graphs:
            raise ValueError("Empty graph batch")
        sizes = tuple(len(g["z"]) for g in graphs)
        device = graphs[0]["v"].device
        periodic = graphs[0]["volume"] is not None
        offsets = []
        labels = []
        start = 0
        for b, g in enumerate(graphs):
            v, i, j, z = (g[k] for k in ("v", "i", "j", "z"))
            if (
                not sizes[b]
                or z.ndim != 1
                or v.shape != (len(i), 3)
                or i.ndim != 1
                or i.shape != j.shape
                or v.requires_grad
                or v.dtype != torch.float64
                or any(t.dtype != torch.long for t in (i, j, z))
                or any(t.device != device for t in (v, i, j, z, g["fc"]))
                or g["fc"].shape != (len(z), 3)
                or g["fc"].dtype != torch.float64
                or (g["volume"] is not None) != periodic
                or not torch.isfinite(g["fc"]).all()
                or not torch.isfinite(v).all()
                or (v.norm(dim=1) < 0.35).any()
                or any(((ix < 0) | (ix >= len(z))).any() for ix in (i, j))
            ):
                raise ValueError("Invalid or incompatible fixed graph")
            offsets.append((i + start, j + start))
            labels.append(z.new_full((len(z),), b))
            start += len(z)
        i, j = (torch.cat(col) for col in zip(*offsets, strict=True))
        node = torch.cat(labels)

        def cat(key):
            return torch.cat([g[key] for g in graphs])

        def scalars(key):
            return torch.tensor(
                [g[key] for g in graphs], dtype=torch.float64, device=device
            )

        volume = scalars("volume") if periodic else None
        if periodic and not ((volume > 0) & torch.isfinite(volume)).all():
            raise ValueError("Invalid cell volume")
        return cls(
            i,
            j,
            cat("z"),
            cat("v"),
            node,
            node[i],
            sizes,
            volume,
            scalars("ec"),
            cat("fc"),
        )
