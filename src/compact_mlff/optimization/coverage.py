"""Adaptive environment targets and greedy whole-configuration experimental design."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .environments import MODES, regions


@dataclass(frozen=True)
class Candidate:
    name: str
    parent: str
    features: np.ndarray
    seconds: float
    relevance: float = 1.
    role: str = 'train'


def distribution(train, probes, errors, radius):
    """Feedback from validation regions, with shrinkage to the global force RMS."""
    if (not np.isfinite(radius) or radius<=0 or probes.shape!=(len(errors),7)
            or not len(errors) or errors.shape!=(len(probes),) or np.any(errors<0)
            or not np.isfinite(errors).all() or not len(train)):
        raise ValueError('Invalid feedback')
    covered = cKDTree(train).query(probes)[0] <= radius
    groups = regions(probes)
    baseline = np.mean(errors**2)
    report = {}
    for i, mode in enumerate(MODES):
        mask = groups==i
        count = int(mask.sum())
        rmse = np.sqrt(((errors[mask]**2).sum()+8*baseline)/(count+8))
        gap = float((~covered[mask]).mean()) if count else 0.
        report[mode] = dict(count=count, uncovered=gap, force_rms=float(rmse),
                            priority=float((.1+gap)*rmse) if count else 0.)
    return float(covered.mean()), report


def design(x):
    """Quadratic map, including cross terms between intra- and intermolecular variables."""
    if x.ndim!=2 or x.shape[1]!=7 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid environment matrix')
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:,i]*x[:,j])) / np.sqrt(len(x))


def select(train, pool, feedback, *, size, seconds, weights, radius, strategy='coverage'):
    """Greedy updates of both information and nearest-neighbor coverage within a batch."""
    w = np.asarray(weights, float)
    if (w.shape!=(4,) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1)
            or not np.isfinite([seconds,radius]).all() or seconds<0 or radius<=0 or size<1
            or strategy not in ('coverage','fps','d_optimal')):
        raise ValueError('Invalid acquisition policy')
    if len({c.name for c in pool})!=len(pool):
        raise ValueError('Duplicate candidate ID')
    pending = {}
    for c in pool:
        if (c.role!='train' or not c.parent or not np.isfinite([c.seconds,c.relevance]).all()
                or c.seconds<=0 or not 0<c.relevance<=1):
            raise ValueError('Only priced training candidates can be acquired')
        f = design(c.features)
        pending[c.name] = (c, f.T@f)
    phi = design(train)
    matrix = np.eye(phi.shape[1]) + phi.T@phi * (len(train)/64)
    known = train
    error = np.asarray([feedback[m]['force_rms'] for m in MODES])
    if not np.isfinite(error).all() or np.any(error<0):
        raise ValueError('Invalid regional estimate')
    error = error/max(error.max(),1e-12)
    chosen = []
    while pending and len(chosen)<size:
        tree = cKDTree(known)
        base = np.linalg.slogdet(matrix)[1]
        scores = []
        for name,(c, gram) in pending.items():
            if c.seconds>seconds:
                continue
            distance = tree.query(c.features)[0]
            if distance.max()<=1e-9:
                continue
            gain = float(np.linalg.slogdet(matrix+gram)[1]-base)
            novelty = float(np.mean(distance>radius))
            proxy = float(error[regions(c.features)].mean())
            terms = [gain/(1+gain), novelty, proxy, c.relevance]
            value = {'coverage':float(w@terms),'fps':float(distance.max()),'d_optimal':gain}[strategy]
            scores.append(dict(id=name,parent=c.parent,seconds=c.seconds,logdet_gain=gain,
                               uncovered=novelty,error_proxy=proxy,relevance=c.relevance,
                               utility_per_second=value/c.seconds))
        if not scores:
            break
        best = min(scores,key=lambda r:(-r['utility_per_second'],r['id']))
        c, gram = pending.pop(best['id'])
        chosen.append(best)
        seconds -= c.seconds
        matrix += gram
        known = np.vstack([known,c.features])
    return chosen


def stopping(history, policy):
    """Keep saturation, budget exhaustion and development targets distinct."""
    last = history[-1]
    if (last['energy']<=policy['energy_goal'] and last['force']<=policy['force_goal']
            and last['worst']<=policy['worst_goal'] and last['coverage']>=policy['coverage_goal']
            and last['stable']):
        return 'DEVELOPMENT_TARGETS_MET'
    if len(history)>policy['patience']:
        tail = history[-policy['patience']:]
        if all(h['gain']<=policy['gain_floor'] and h['improvement_per_hour']<=policy['rate_floor']
               for h in tail):
            return 'REVIEW_REPRESENTATION_OR_SAMPLING'
    if len(history)-1>=policy['rounds'] or last['added']>=policy['labels']:
        return 'LABEL_OR_ROUND_LIMIT'
    if last['spent']>=policy['seconds']:
        return 'COST_LIMIT'
    return None
