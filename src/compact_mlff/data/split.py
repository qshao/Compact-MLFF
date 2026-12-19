"""Frozen role manifests and content-aware training/holdout firewall."""
import hashlib
from pathlib import Path
import numpy as np

def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def make_split(records, seed, fractions=(.8,.1,.1)):
    if len({r.id for r in records}) != len(records):
        raise ValueError('Duplicate configuration IDs')
    if len(records)<3 or len(fractions)!=3 or min(fractions)<=0 or not np.isclose(sum(fractions),1):
        raise ValueError('Invalid split size/fractions')
    known = [r.group_id is not None for r in records]
    grouped = all(known)
    if any(known) and not grouped:
        raise ValueError('Mixed known/unknown grouping: resolve explicitly')
    groups = {}
    for r in records:
        groups.setdefault(r.group_id if grouped else r.id, []).append(r.id)
    keys = sorted(groups)
    np.random.default_rng(seed).shuffle(keys)
    if len(keys)<3:
        raise ValueError('At least three independent split units required')
    ntrain = min(len(keys)-2,max(1,int(fractions[0]*len(keys))))
    nvalid = min(len(keys)-ntrain-1,max(1,int(fractions[1]*len(keys))))
    parts = [keys[:ntrain],keys[ntrain:ntrain+nvalid],keys[ntrain+nvalid:]]
    result = {role: [i for key in part for i in groups[key]]
              for role,part in zip(['train','valid','test'],parts)}
    result['strategy'] = 'verified_group' if grouped else 'exploratory_frame_holdout'
    return result

def enforce_firewall(training_paths, frozen_holdout):
    frozen = Path(frozen_holdout).resolve()
    digest = sha256(frozen)
    for path in training_paths:
        p = Path(path).resolve()
        if p == frozen or sha256(p) == digest:
            raise ValueError(f'Frozen holdout leaked into training input: {p}')
