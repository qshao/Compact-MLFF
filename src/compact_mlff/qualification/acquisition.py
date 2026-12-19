"""One finite water acquisition round. No confirmation coordinates or errors are inputs."""
import numpy as np
from scipy.stats import spearmanr
from .diagnostics import ensemble_disagreement


def acquire(rows, distances, energies, forces, validation_forces):
    ids = [row['id'] for row in rows]
    if (len(ids) != len(set(ids)) or any(r['role'] not in ('train','valid') for r in rows)
            or any(r['role']=='valid' and not r['initial'] for r in rows)):
        raise ValueError('Acquisition requires distinct development rows')
    distances = np.asarray(distances, float)
    if (distances.shape != (len(rows),len(rows)) or not np.isfinite(distances).all()
            or not np.allclose(distances,distances.T) or np.any(distances<0)):
        raise ValueError('Invalid diversity matrix')
    valid = [i for i,r in enumerate(rows) if r['role']=='valid']
    train = [i for i,r in enumerate(rows) if r['role']=='train' and r['initial']]
    if not train or len({rows[i]['group'] for i in valid})<2 or set(validation_forces)!={ids[i] for i in valid}:
        raise ValueError('Expected validation targets from at least two parents')
    if {rows[i]['group'] for i in valid} & {rows[i]['group'] for i in train}:
        raise ValueError('Shared trajectory across roles')
    _, spread = ensemble_disagreement(energies,forces)
    reference = np.asarray([validation_forces[ids[i]] for i in valid])
    mean = np.mean(forces,axis=0)
    if len(spread)!=len(ids) or reference.shape!=mean[valid].shape or not np.isfinite(reference).all():
        raise ValueError('Misaligned validation predictions')
    errors = np.sqrt(np.mean((mean[valid]-reference)**2,axis=(1,2)))
    x = spread[valid]
    rho = float(spearmanr(x,errors).statistic) if np.ptp(x)>0 and np.ptp(errors)>0 else 0.
    scale = float((x@errors)/(x@x)) if x@x>0 else 0.
    use_spread = rho>0 and scale>0
    selected, scores = [], {}
    for group in sorted({rows[i]['group'] for i in train}):
        options = [i for i,r in enumerate(rows) if r['group']==group and r['role']=='train' and not r['initial']]
        if not options:
            raise ValueError('No remaining training candidate')
        for i in options:
            scores[ids[i]] = float(scale*spread[i] if use_spread else distances[i,train].min())
        selected.append(min((ids[i] for i in options),key=lambda k:(-scores[k],k)))
    return dict(chosen=selected, scores=scores, validation_ids=[ids[i] for i in valid],
                validation_rmse_eV_A=errors.tolist(), spread_eV_A=x.tolist(),
                calibration_scale=scale, rank_correlation=rho,
                strategy='scaled_disagreement' if use_spread else 'maximin_geometry',
                uncertainty_claim=False)
