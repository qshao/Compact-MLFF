"""Symmetries and finite-difference checks of actual total model E/F.

Constant reference-gauge offsets are excluded here to avoid cancellation; their
force derivative is exactly zero and invertibility is tested separately.
"""
import numpy as np


def numerical_checks(atoms,calculator,precision='float64',seed=20261115):
    rng=np.random.default_rng(seed)
    def ef(a):
        calculator.reset()
        a=a.copy(); a.calc=calculator
        e=float(a.get_potential_energy()); f=a.get_forces()
        if not np.isfinite(e) or not np.isfinite(f).all(): raise ValueError('Nonfinite E/F')
        return e,f
    e,f=ef(atoms)
    noise_e=max(abs(ef(atoms)[0]-e) for _ in range(3))
    force_scale=max(1.,float(np.max(abs(f))))
    # Tolerances distinguish fp64 autograd from native fp32 accumulation.
    energy_tol=1e-7 if precision=='float64' else max(2e-3,20*noise_e)
    force_tol=1e-6 if precision=='float64' else 2e-3*force_scale
    cases={}
    def check(name,b,expected_f):
        be,bf=ef(b)
        de=abs(be-e); df=float(np.max(abs(bf-expected_f)))
        cases[name]={'energy_abs_eV':de,'force_max_abs_eV_per_A':df,
                     'pass':bool(de<=energy_tol and df<=force_tol)}
    b=atoms.copy(); b.positions+=[.371,.192,.523]; check('translation',b,f)
    b=atoms.copy(); b.rotate(37,[1,2,3],rotate_cell=True)
    # ASE rotate positions/cell with an orthogonal row-vector transform.
    from scipy.spatial.transform import Rotation
    rot=Rotation.from_rotvec(np.array([1,2,3])/np.sqrt(14)*np.deg2rad(37)).as_matrix()
    check('rotation_positions_and_cell',b,f@rot.T)
    perm=np.arange(len(atoms))
    for z in np.unique(atoms.numbers):
        indices=np.flatnonzero(atoms.numbers==z); perm[indices]=rng.permutation(indices)
    check('equivalent_atom_permutation',atoms[perm],f[perm])
    b=atoms.copy(); b.positions[0]+=b.cell[0]; check('periodic_image_shift',b,f)
    b=atoms.copy(); b.wrap(); check('periodic_wrapping',b,f)
    # Replication preserves the infinite periodic structure, including cells
    # where cutoff exceeds half a cell height. Never count replicas as new data.
    replicated=atoms.repeat((2,2,2))
    er,fr=ef(replicated)
    de=abs(er/8-e); df=float(np.max(abs(fr-np.tile(f,(8,1)))))
    cases['periodic_replication_2x2x2']={'energy_abs_eV':de,'force_max_abs_eV_per_A':df,
                                      'pass':bool(de<=energy_tol and df<=force_tol)}
    components=rng.choice(len(atoms)*3,size=min(12,len(atoms)*3),replace=False)
    steps=[1e-3,3e-4,1e-4] if precision=='float64' else [2e-2,1e-2,5e-3]
    fd=[]
    for h in steps:
        errors=[]
        for index in components:
            atom,axis=divmod(int(index),3)
            plus=atoms.copy(); minus=atoms.copy()
            plus.positions[atom,axis]+=h; minus.positions[atom,axis]-=h
            derivative=-(ef(plus)[0]-ef(minus)[0])/(2*h)
            errors.append(float(derivative-f[atom,axis]))
        fd.append({'displacement_A':h,'max_abs_eV_per_A':float(np.max(abs(np.array(errors)))),
                   'rms_eV_per_A':float(np.sqrt(np.mean(np.array(errors)**2))),'residuals':errors})
    fd_tol=1e-4*force_scale if precision=='float64' else .005+.01*force_scale+5*noise_e/min(steps)
    # Require two steps to agree with forces, rather than a lucky single displacement.
    fd_pass=sum(row['max_abs_eV_per_A']<=fd_tol for row in fd)>=2
    return {'status':'PASS' if all(c['pass'] for c in cases.values()) and fd_pass else 'FAIL',
            'precision':precision,'repeat_energy_noise_eV':noise_e,'symmetries':cases,
            'symmetry_tolerances':{'energy_eV':energy_tol,'force_eV_per_A':force_tol},
            'finite_difference':fd,'finite_difference_components':components.tolist(),
            'finite_difference_tolerance_eV_per_A':fd_tol,'finite_difference_pass':fd_pass,
            'stress':'NOT_TESTED: stress/virial convention integration deferred',
            'interpretation':'Numerical consistency only; no physical-property validation'}
