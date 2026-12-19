"""Measured accuracy/full-MD cost front; never force a scientific winner."""
import math


def measured_candidates(records):
    selected=[]
    for item in records:
        if item.get('eligibility') not in ['ELIGIBLE_ENGINEERING_ONLY','ELIGIBLE_SCIENTIFIC']:continue
        error=item.get('total_force_RMSE_eV_A');cost=item.get('MD_seconds_per_step')
        if error is None or cost is None:continue
        if not math.isfinite(error) or error<0 or not math.isfinite(cost) or cost<=0:
            raise ValueError('Invalid measured Pareto metric')
        if item.get('benchmark_repeats',0)<3 or item.get('benchmark_measured') is not True:
            continue
        selected.append(item)
    return selected


def nondominated(records):
    rows=measured_candidates(records)
    def dominates(a,b):
        av=(a['total_force_RMSE_eV_A'],a['MD_seconds_per_step']);bv=(b['total_force_RMSE_eV_A'],b['MD_seconds_per_step'])
        return all(x<=y for x,y in zip(av,bv)) and any(x<y for x,y in zip(av,bv))
    return [row for row in rows if not any(dominates(other,row) for other in rows)]


def selection_report(records):
    measured=measured_candidates(records)
    scientific=[row for row in measured if row['eligibility']=='ELIGIBLE_SCIENTIFIC']
    winner=min(scientific,key=lambda row:row['MD_seconds_per_step']) if scientific else None
    return {'scientific_selection':winner['candidate_id'] if winner else 'NO_QUALIFIED_MODEL',
        'engineering_fastest':min(measured,key=lambda row:row['MD_seconds_per_step'])['candidate_id'] if measured else None,
        'pareto_candidate_ids':[row['candidate_id'] for row in nondominated(records)],
        'all_candidates':records,'scope':'Specified atom count/protocol only; cross-engine application throughput, not intrinsic network speed. Different physical Hamiltonians remain identified.'}
