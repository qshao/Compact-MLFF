"""Read-only verification of a completed iterative water campaign."""
import json
from pathlib import Path

from compact_mlff.data.split import sha256
from compact_mlff.project import project_root
from .coverage import stopping


def _read(path, digest=None):
    path = Path(path)
    if digest is not None and sha256(path)!=digest:
        raise ValueError(f'Changed evidence: {path}')
    return json.loads(path.read_text())


def _model(folder, seed, metrics):
    model = folder/f'nep-{seed}'
    feedback = _read(folder/'feedback.json')
    evaluation = _read(model/'evaluation.json',feedback['evaluation'])
    receipt = _read(model/'trained.json',evaluation['trained'])
    artifact = _read(receipt['artifact'],receipt['artifact_sha256'])
    if (receipt['dataset']!=metrics['dataset'] or receipt['model']!=metrics['model']
            or sha256(artifact['model_path'])!=metrics['model'] or evaluation['seed']!=seed):
        raise ValueError('Model or dataset mismatch')
    errors = evaluation['validation']['error']
    runs = evaluation['nve_smoke']
    stable = len(runs)==3 and all(run['status']=='PASS' for run in runs)
    if (stable!=metrics['stable'] or errors['energy_eV_per_atom']['RMSE']!=metrics['energy']
            or errors['force_components_eV_per_A']['RMSE']!=metrics['force']
            or max(feedback['errors'])!=metrics['worst']):
        raise ValueError('Development diagnostics changed')
    for run in runs:
        if run['status']=='PASS':
            md = _read(Path(run['path'])/'md_report.json',run['report_sha256'])
            if md['model_sha256']!=metrics['model']:
                raise ValueError('MD checkpoint mismatch')
    return receipt['seconds']


def report(directory):
    root = Path(directory).resolve()
    summary = _read(root/'summary.json')
    lock = _read(root/'policy.json',summary['policy'])
    cfg = lock['config']
    plan = _read(root/'plan.json')
    pool = _read(root/'pool.json')
    source = project_root()/cfg['source']
    original = _read(source/'round1/dataset.json',cfg['manifest_sha256'])
    if (plan['policy']!=summary['policy'] or pool['policy']!=summary['policy']
            or summary['application_validated'] is not False or not summary['development_only']
            or lock['live']!=summary['live'] or plan['method']!=original['provenance']['method']):
        raise ValueError('Invalid campaign binding')
    source_pool = _read(source/'pool.json',original['pool'])
    if (pool['source']!=original['pool'] or pool['rows']!=[row for row in source_pool['rows']
            if row['id'] in original['labels']]):
        raise ValueError('Development pool differs from original')
    history = summary['history']
    if not history or len(history)>cfg['rounds']+1:
        raise ValueError('Unexpected iteration count')
    train = [r['id'] for r in pool['rows'] if r['role']=='train' and (lock['live'] or r['initial'])]
    valid = original['splits']['valid']
    labels = {name:original['labels'][name] for name in train+valid}
    seed = plan['seeds'][lock['gpu']]
    acquired, results = [], []
    spent = 0.
    for i,metrics in enumerate(history):
        folder = root/f'round{i+1}'
        dataset = _read(folder/'dataset.json',metrics['dataset'])
        if (metrics!=_read(folder/'metrics.json') or dataset['splits']!={'train':train,'valid':valid}
                or dataset['energy_gauge']['fitted_ids']!=train or metrics['training_count']!=len(train)
                or metrics['added']!=len(acquired) or metrics['spent']!=spent
                or dataset['pool']!=sha256(root/'pool.json')
                or dataset['reservation']['sha256']!=sha256(root/'plan.json')
                or dataset['labels']!=labels):
            raise ValueError('Training lineage or cost changed')
        for name,digest in dataset['labels'].items():
            if name in original['labels'] and digest!=original['labels'][name]:
                raise ValueError('Source label changed')
        for entry in dataset['files']['nep'].values():
            if sha256(entry['path'])!=entry['sha256']:
                raise ValueError('Changed training or validation export')
        fit_seconds = _model(folder,seed,metrics)
        result = dict(iteration=i,train=len(train),validation=len(valid),coverage=metrics['coverage'],
                      energy_meV_atom=1000*metrics['energy'],force_meV_A=1000*metrics['force'],
                      worst_water_meV_A=1000*metrics['worst'],nve_smoke=metrics['stable'],
                      cumulative_label_seconds=spent,fit_seconds=fit_seconds)
        results.append(result)
        reason = stopping(history[:i+1],cfg)
        if reason:
            if i!=len(history)-1:
                raise ValueError('Acquisition continued past stopping rule')
            break
        decision = _read(folder/'selection.json')
        trial = _read(folder/'proposals.json',decision['proposals'])
        options = {r['id']:r for r in trial['rows']}
        chosen = decision['chosen']
        if (decision['metrics']!=sha256(folder/'metrics.json') or len(chosen)>cfg['batch']
                or len(chosen)+len(acquired)>cfg['labels']
                or sum(r['seconds'] for r in chosen)>cfg['seconds']-spent+1e-8):
            raise ValueError('Invalid acquisition budget or feedback')
        if not chosen:
            reason = 'NO_AFFORDABLE_NOVEL_FRAME' if options else 'POOL_EXHAUSTED'
            break
        result['next_batch'] = []
        for pick in chosen:
            if spent>=cfg['seconds']:
                break
            name = pick['id']
            row = options[name]
            if (row['role']!='train' or name in train+valid or pick['parent']!=row['group']
                    or plan['groups'][row['group']]['role']!='train'):
                raise ValueError('Invalid acquisition role or duplicate')
            base = root if lock['live'] else source
            marker = base/'labels'/name/'verified.json'
            receipt = _read(marker)
            if receipt['row']!=row or sha256(receipt['result'])!=receipt['result_sha256']:
                raise ValueError('Changed label')
            if i+1>=len(history):
                raise ValueError('Missing retraining step')
            following = _read(root/f'round{i+2}'/'dataset.json',history[i+1]['dataset'])
            labels[name] = sha256(marker)
            if following['labels'][name]!=labels[name]:
                raise ValueError('Missing acquired label')
            spent += receipt['seconds']
            train.append(name)
            acquired.append(name)
            result['next_batch'].append(dict(id=name,mode=row.get('mode','replay'),
                                              logdet_gain=pick['logdet_gain'],seconds=receipt['seconds']))
        actual = _read(folder/'acquired.json')
        if actual['ids']!=acquired or actual['seconds']!=spent or actual['receipts']!=labels:
            raise ValueError('Acquisition ledger changed')
    if (reason!=summary['status'] or acquired!=summary['added'] or len(results)!=len(history)):
        raise ValueError('Unverified stopping decision')
    return dict(mode='live' if lock['live'] else 'replay',strategy=cfg['strategy'],status=reason,
                application_validated=False,iterations=results)
