"""Synchronized wall-time calculator measurements; cache reset for each call."""
import time
import numpy as np


def calculator_benchmark(atoms,calculator,backend,warmup=3,calls=10,repeats=3,invalidate=None):
    if warmup<1 or repeats<3 or calls<1: raise ValueError('Warmup and >=3 repeats required')
    a=atoms.copy();a.calc=calculator
    if backend=='mace':
        import torch
        synchronize=torch.cuda.synchronize
    else:
        # Native GPUMD subprocess completion synchronizes its GPU workload.
        synchronize=lambda:None
    def evaluate():
        # Nested additive wrappers need to invalidate their underlying ASE
        # calculators too, otherwise identical-geometry timing measures a cache.
        (invalidate or calculator.reset)()
        e=a.get_potential_energy();f=a.get_forces()
        if not np.isfinite(e) or not np.isfinite(f).all(): raise ValueError('Nonfinite benchmark output')
    for _ in range(warmup): evaluate()
    samples=[]
    for _ in range(repeats):
        synchronize();start=time.perf_counter()
        for _ in range(calls): evaluate()
        synchronize();elapsed=time.perf_counter()-start
        samples.append({'calls':calls,'elapsed_s':elapsed,'calls_per_s':calls/elapsed,
                        'atom_evaluations_per_s':calls*len(a)/elapsed})
    return {'backend':backend,'atoms':len(a),'warmup_calls':warmup,'repeats':samples,
            'scope':'energy+force calculator wall-time including neighbor build and adapter overhead',
            'comparison':'Cross-engine application cost; not an intrinsic model speed comparison'}


def neighbor_policy(atoms,backend,cutoff_A):
    """Describe the exact pinned branch selected for this periodic box."""
    if backend=='mace':
        return {'implementation':'MACE 0.3.17 matscipy periodic neighborhood',
                'update':'rebuilt for every uncached ASE force evaluation',
                'radial_cutoff_A':float(cutoff_A),'multiple_images':'included by returned image shifts'}
    heights=1/np.linalg.norm(np.linalg.inv(atoms.cell.array),axis=0)
    small=bool(np.any(heights<=2.5*(cutoff_A+1.0)))
    return {'implementation':'GPUMD 5.9.1 NEP/qNEP native neighborhood',
            'branch':'small_box' if small else 'large_box',
            'update':'enumerate periodic-image neighbors every force call' if small else
                     'native candidate Verlet manager; 1 A skin, half-skin displacement rebuild criterion',
            'radial_cutoff_A':float(cutoff_A),'cell_plane_heights_A':heights.tolist(),
            'expanded_image_cells':np.ceil(2*cutoff_A/heights).astype(int).tolist(),
            'source':'src/force/nep.cu:get_expanded_box, compute_small_box; nep_charge.cu equivalent'}
