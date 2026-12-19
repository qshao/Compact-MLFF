"""Small validated water-only workflow schema; not an upstream backend config."""
from pathlib import Path
import yaml
import math


def load_config(path):
    c=yaml.safe_load(Path(path).read_text())
    if not isinstance(c,dict): raise ValueError('Config must be a YAML mapping')
    for key in ['project','mode','hardware','domain','reference_data','models','validation']:
        if key not in c: raise ValueError(f'Missing config key: {key}')
    if c['mode'] not in {'smoke','research'}: raise ValueError('Unknown run mode')
    d=c['domain']
    if (d['elements']!=['H','O'] or d['periodic']!=[True,True,True] or d['total_charge_e']!=0
        or d['chemical_scope']!='neutral_liquid_water'):
        raise ValueError('Only neutral fully periodic liquid water supported')
    if c['hardware']['max_concurrent_gpu_jobs']!=1 or c['hardware']['device']!='cuda:0':
        raise ValueError('Use one sequential GPU job on cuda:0; select physical device via CUDA_VISIBLE_DEVICES')
    for backend,model in c['models'].items():
        if backend not in {'mace','nep'}: raise ValueError('Unknown backend')
        for key in ['epochs','generations','batch_size','channels','neurons','population']:
            if key in model and (type(model[key]) is not int or model[key]<=0):
                raise ValueError(f'Invalid positive integer: {backend}.{key}')
    if c.get('long_range',{}).get('enabled'):
        candidate=c['long_range'].get('candidate')
        if candidate not in {'native_qnep','mace_les'}:
            raise ValueError('Only version-checked native_qnep or mace_les supported')
        expected='mace' if candidate=='mace_les' else 'nep'
        if set(c['models'])!={expected}:
            raise ValueError('Long-range configuration must name its single matching backend')
        if candidate=='mace_les':
            from compact_mlff.backends.les import verify_les_arguments
            verify_les_arguments(c['long_range']['les_arguments'])
    v=c['validation']
    for key in ['timestep_fs','temperature_K','maximum_force_eV_per_A','maximum_energy_excursion_eV_per_atom']:
        if key in v and (not isinstance(v[key],(int,float)) or not math.isfinite(v[key]) or v[key]<=0):
            raise ValueError(f'Invalid finite positive MD parameter: {key}')
    if type(v['nve_steps']) is not int or v['nve_steps']<2:
        raise ValueError('At least two finite NVE steps required')
    if type(v['seed']) is not int:
        raise ValueError('Explicit integer velocity seed required')
    return c
