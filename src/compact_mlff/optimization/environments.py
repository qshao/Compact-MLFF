"""Periodic water environment descriptors and topology-preserving proposals."""
import numpy as np
from ase.geometry import find_mic

from compact_mlff.physics.water import infer_molecules

# Dimensionless coordinates with fixed physical scales, never fitted on the pool.
CENTRE = np.array([.94, .99, 105., 2.8, 3.25, 1.85, 4.])
SCALE = np.array([.05, .05, 9., .25, .4, .3, 1.5])
MODES = ('contact', 'open', 'stretch', 'bend')


def describe(atoms):
    """One row per oxygen, symmetric in the attached H pair."""
    mol = np.asarray(infer_molecules(atoms))
    if len(mol) < 5:
        raise ValueError('At least five waters required')
    o = mol[:, 0]
    bonds = atoms.positions[mol[:, 1:]] - atoms.positions[o, None]
    vectors, lengths = find_mic(bonds.reshape(-1, 3), atoms.cell, atoms.pbc)
    unit = (vectors / lengths[:, None]).reshape(-1, 2, 3)
    angle = np.degrees(np.arccos(np.clip((unit[:, 0]*unit[:, 1]).sum(axis=1), -1, 1)))
    dist = atoms.get_all_distances(mic=True)[o]
    oo = np.sort(dist[:, o], axis=1)[:, 1:]
    oh = dist[:, mol[:, 1:].ravel()].reshape(len(o), len(o), 2)
    oh[np.arange(len(o)), np.arange(len(o))] = np.inf
    coordination = (1 / (1 + np.exp(np.clip((oo-3.35)/.1, -50, 50)))).sum(axis=1)
    features = np.column_stack((np.sort(lengths.reshape(-1, 2)), angle,
                                oo[:, 0], oo[:, 3], oh.min(axis=(1, 2)), coordination))
    return (features-CENTRE)/SCALE


def regions(x):
    """Assign a dominant local distortion for allocating the next proposal pool."""
    scores = np.column_stack((-x[:, 3], x[:, 3], np.max(abs(x[:, :2]), axis=1), abs(x[:, 2])))
    return np.argmax(scores, axis=1)


def perturb(parent, mode, rng):
    """Change local geometry while keeping the same cell, composition and parent."""
    if mode not in MODES:
        raise ValueError('Unknown proposal mode')
    a = parent.copy()
    mol = np.asarray(infer_molecules(a))
    idx = rng.choice(len(mol), size=max(1, len(mol)//(4 if mode=='stretch' else 8)), replace=False)
    for i in idx:
        oxygen, h, other = mol[i]
        if mode in ('contact', 'open'):
            v = a.get_distances(oxygen, mol[:, 0], mic=True, vector=True)
            nearest = np.argsort(np.linalg.norm(v, axis=1))[1]
            delta = v[nearest] / np.linalg.norm(v[nearest])
            a.positions[mol[i]] += delta * rng.uniform(.06, .14) * (1 if mode=='contact' else -1)
        else:
            u, v = a.get_distances(oxygen, [h, other], mic=True, vector=True)
            direction = u / np.linalg.norm(u)
            sign = rng.choice([-1, 1])
            if mode=='stretch':
                a.positions[h] += direction * rng.uniform(.035, .075) * sign
            else:
                tangent = v - (v @ direction)*direction
                tangent /= np.linalg.norm(tangent)
                angle = np.radians(rng.uniform(5, 11))*sign
                a.positions[h] += (np.cos(angle)-1)*u + np.sin(angle)*np.linalg.norm(u)*tangent
    if not np.array_equal(mol, infer_molecules(a)):
        raise ValueError('Topology changed')
    d = a.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    if d.min()<.65 or d[np.ix_(mol[:,0],mol[:,0])].min()<2.2:
        raise ValueError('Severe contact')
    return a
