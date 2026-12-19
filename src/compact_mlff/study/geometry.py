"""Geometry-only proposals for ordered, whole molecular blocks. No calculators."""

from itertools import product

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from scipy.spatial.transform import Rotation

from .chemistry import domain

OPERATIONS = {
    "pack",
    "cluster",
    "rotate",
    "translate",
    "compress",
    "coordinate",
    "distort",
    "strain",
    "interface",
    "stretch",
    "bend",
    "torsion",
}


class Reject(ValueError):
    """One proposal failed a geometric screen."""


def separation(a, vectors):
    if not a.pbc.any():
        return vectors
    return find_mic(vectors, a.cell, a.pbc)[0]


def blocks(a, sizes):
    if len(a) % sum(sizes):
        raise ValueError("Block lengths must tile each seed exactly")
    boundaries = np.cumsum([0] + sizes * (len(a) // sum(sizes)))
    return [np.arange(i, j) for i, j in zip(boundaries[:-1], boundaries[1:], strict=True)]


def topology(a, groups):
    """Require each molecule to be contiguous and already whole across cell boundaries."""
    bonds = []
    for ids in groups:
        xyz = a.positions[ids]
        radii = covalent_radii[a.numbers[ids]]
        d = np.linalg.norm(xyz[:, None] - xyz, axis=2)
        graph = (d > 0) & (d < 1.2 * (radii[:, None] + radii))
        if len(component(graph, 0)) != len(ids):
            raise ValueError(
                "Disconnected molecule. Check block ordering and unwrap molecules first"
            )
        bonds.append(graph)
    return bonds


def component(graph, root):
    seen = {root}
    stack = [root]
    while stack:
        for i in np.flatnonzero(graph[stack.pop()]):
            if i not in seen:
                seen.add(i)
                stack.append(i)
    return sorted(seen)


def deform(x, graph, op, u, strength):
    # Move an entire branch about a bridge. Never tear a ring.
    options = []
    for i, j in zip(*np.where(graph), strict=True):
        if op == "torsion" and (graph[i].sum() < 2 or graph[j].sum() < 2):
            continue
        if op == "bend" and graph[i].sum() < 2:
            continue
        cut = graph.copy()
        cut[i, j] = cut[j, i] = False
        branch = component(cut, j)
        if i not in branch:
            options.append((i, j, branch))
    if not options:
        raise Reject("no_suitable_bond")
    i, j, branch = options[int(u * len(options))]
    axis = x[j] - x[i]
    if op == "stretch":
        x[branch] += 0.12 * strength * axis
        return
    angle = 0.7 * strength
    if op == "bend":
        k = next(k for k in np.flatnonzero(graph[i]) if k != j)
        axis = np.cross(axis, x[k] - x[i])
        angle = 0.22 * strength
    if np.linalg.norm(axis) < 1e-8:
        raise Reject("singular_angle")
    rot = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis))
    x[branch] = x[i] + rot.apply(x[branch] - x[i])


def build(seed, groups, graphs, op, mode, u, spec, rng):
    """Return a fresh geometry, source molecule indices and transformed block indices."""
    n = len(groups)
    index = int(u[0] * n)
    centers = np.array([seed.positions[g].mean(axis=0) for g in groups])
    local = [seed.positions[g] - c for g, c in zip(groups, centers, strict=True)]
    scale = {"explore": 0.7, "exploit": 0.25, "stress": 1.0}[mode]
    sign = 1 if u[1] > 0.5 else -1
    strength = sign * scale * (0.4 + 0.6 * u[2])
    direction = Rotation.random(random_state=rng).apply([1.0, 0.0, 0.0])
    source = list(range(n))
    cell = seed.cell.array.copy()
    if op in ("pack", "cluster"):
        size = spec["sizes"][int(u[3] * len(spec["sizes"]))]
        if op == "cluster":
            if seed.pbc.any() or size > n:
                raise Reject("cluster_requires_isolated_subset")
            distances = np.linalg.norm(centers - centers[index], axis=1)
            source = np.argsort(distances)[:size].tolist()
            centers = centers[source].copy()
            centers += rng.normal(size=centers.shape) * scale * 0.12
        else:
            source = [i % n for i in range(size)]
            # Nearly cubic, jittered grid with independent uniform rigid rotations.
            side = int(np.ceil(np.cbrt(size)))
            spacing = spec["spacing_A"] * (1 + 0.2 * strength)
            grid = np.array(list(product(range(side), repeat=3)), float)
            centers = (
                grid[rng.permutation(len(grid))[:size]]
                + 0.5
                + rng.uniform(-0.075, 0.075, (size, 3)) * scale
            ) * spacing
            if seed.pbc.all():
                cell = np.eye(3) * side * spacing
        local = [
            Rotation.random(random_state=rng).apply(local[k]) if op == "pack" else local[k]
            for k in source
        ]
    elif op in ("strain", "interface"):
        if not seed.pbc.all():
            raise Reject("periodic_only")
        transform = np.eye(3)
        if op == "interface":
            transform[2, 2] += spec["gap_A"] * (1 + strength * 0.2) / np.linalg.norm(cell[2])
            cell = transform @ cell
            centers = (centers @ np.linalg.inv(seed.cell.array) % 1) @ seed.cell.array
        else:
            transform *= 1 + 0.1 * strength
            transform[0, 1] = 0.15 * strength
            cell = cell @ transform
            centers = centers @ transform
    elif op == "translate":
        centers[index] += direction * strength * 0.7
    elif op == "rotate":
        local[index] = Rotation.from_rotvec(direction * strength * np.pi).apply(local[index])
    elif op in ("compress", "coordinate"):
        if n < 2:
            raise Reject("needs_neighbors")
        delta = separation(seed, centers - centers[index])
        distances = np.linalg.norm(delta, axis=1)
        distances[index] = np.inf
        near = np.argsort(distances)
        if op == "compress":
            centers[near[0]] -= delta[near[0]] * 0.27 * abs(strength)
        else:
            count = min(n - 1, 1 + int(5 * u[3]))
            centers[near[:count]] += delta[near[:count]] * 0.25 * strength
    elif op == "distort":
        local[index] += rng.uniform(-0.06, 0.06, local[index].shape) * scale
    else:
        deform(local[index], graphs[index], op, u[3], strength)
    selection = [groups[k] for k in source]
    a = Atoms(
        numbers=seed.numbers[np.concatenate(selection)],
        cell=cell,
        pbc=seed.pbc,
        positions=np.concatenate([c + x for c, x in zip(centers, local, strict=True)]),
    )
    return a, source, blocks(a, [len(g) for g in selection])


def screen(a, seed, groups, graphs, source, result, spec, native_cutoff):
    if len(a) < 2 or a.numbers.sum() % 2 or domain(a) != domain(seed):
        raise Reject("outside_domain")
    if a.pbc.all():
        heights = 1 / np.linalg.norm(np.linalg.inv(a.cell.array), axis=0)
        # Include self images and species-specific contacts even for a one-site molecule.
        self_image = max(
            [1.24 * 2 * float(covalent_radii[z]) for z in a.numbers]
            + [spec["min_contact_A"], *spec["contacts_A"].values()]
        )
        if heights.min() <= max(self_image, 2 * native_cutoff):
            raise Reject("cell_too_small")
    labels = np.empty(len(a), int)
    for k, (parent, ids) in enumerate(zip(source, result, strict=True)):
        labels[ids] = k
        i, j = np.where(np.triu(graphs[parent], 1))
        old = seed.positions[groups[parent]]
        new = a.positions[ids]
        ratios = np.linalg.norm(new[i] - new[j], axis=1) / np.linalg.norm(old[i] - old[j], axis=1)
        if np.any((ratios < 0.8) | (ratios > 1.2)):
            raise Reject("bond_limit")
    i, j = np.triu_indices(len(a), 1)
    delta = a.positions[i] - a.positions[j]
    mic = separation(a, delta)
    same = labels[i] == labels[j]
    if not np.allclose(mic[same], delta[same], atol=1e-6):
        raise Reject("molecule_too_large_for_cell")
    d = np.linalg.norm(mic, axis=1)
    r = covalent_radii[a.numbers]
    minimum = np.maximum(spec["min_contact_A"], 1.24 * (r[i] + r[j]))
    if d.min() < 0.35 or np.any(d[~same] < minimum[~same]):
        raise Reject("short_contact")
    for pair, limit in spec["contacts_A"].items():
        z1, z2 = pair.split("-")
        s = np.array(a.get_chemical_symbols())
        match = ((s[i] == z1) & (s[j] == z2)) | ((s[i] == z2) & (s[j] == z1))
        if np.any(d[match & ~same] < limit):
            raise Reject("pair_contact")
    try:
        new_graphs = topology(a, result)
    except ValueError as exc:
        raise Reject("changed_connectivity") from exc
    if any(not np.array_equal(g, graphs[p]) for g, p in zip(new_graphs, source, strict=True)):
        raise Reject("changed_connectivity")
    return float(d.min()), float(d[~same].min()) if (~same).any() else None
