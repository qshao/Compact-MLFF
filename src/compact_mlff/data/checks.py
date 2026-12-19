"""Geometry-based duplicate candidates, invariant to rigid transformations.

Pair-distance fingerprints are conservative: homometric distinct structures may
be excluded too. Quantization detects near duplicates within a bin, not all
possible neighbors across bin boundaries; independent trajectories remain needed.
"""
import hashlib
import numpy as np

def geometry_fingerprint(atoms, decimals=4):
    distances = atoms.get_all_distances(mic=True)
    i,j = np.triu_indices(len(atoms), 1)
    z = atoms.numbers
    columns = []
    for a,b in [(1,1),(1,8),(8,8)]:
        mask = ((z[i]==a)&(z[j]==b)) | ((z[i]==b)&(z[j]==a))
        columns.extend(np.round(np.sort(distances[i[mask],j[mask]]), decimals).tolist())
    # Include cell metric eigenvalues and species counts; rotation-invariant.
    cell_metric = atoms.cell.array @ atoms.cell.array.T
    prefix = [sum(z==1),sum(z==8), *np.round(np.linalg.eigvalsh(cell_metric),decimals)]
    return hashlib.sha256(np.asarray(prefix+columns,dtype='<f8').tobytes()).hexdigest()
