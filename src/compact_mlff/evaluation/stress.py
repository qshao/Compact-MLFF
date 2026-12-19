"""Check ASE tensile-positive stress against cell-strain energy derivatives."""
import numpy as np


def stress_consistency(atoms, calculator, precision='float64'):
    if precision not in {'float64', 'float32'}:
        raise ValueError('Explicit float precision required')
    if not atoms.pbc.all() or atoms.get_volume() <= 0:
        raise ValueError('Fully periodic nondegenerate cell required')
    a = atoms.copy()
    a.calc = calculator
    analytic = np.asarray(a.get_stress(voigt=True))
    if analytic.shape != (6,) or not np.isfinite(analytic).all():
        raise ValueError('Finite ASE Voigt stress required')
    volume = a.get_volume()
    basis = []
    for i, j in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]:
        e = np.zeros((3, 3))
        if i == j:
            e[i, j] = 1
        else:
            e[i, j] = e[j, i] = .5
        basis.append(e)
    rows = []
    # Native fp32 energy noise limits how small a cell perturbation is useful.
    steps = [1e-3, 5e-4, 2.5e-4] if precision == 'float32' else [2e-4, 1e-4, 5e-5]
    atol, rtol = (5e-5, .002) if precision == 'float32' else (1e-7, 2e-4)
    for h in steps:
        numerical = []
        for strain in basis:
            energies = []
            for sign in [-1, 1]:
                b = atoms.copy()
                b.set_cell(atoms.cell.array @ (np.eye(3) + sign*h*strain), scale_atoms=True)
                b.calc = calculator
                energies.append(b.get_potential_energy())
            if not np.isfinite(energies).all():
                raise ValueError('Nonfinite strained energy')
            numerical.append((energies[1]-energies[0])/(2*h*volume))
        residual = np.asarray(numerical) - analytic
        rows.append({'strain': h, 'numerical_eV_per_A3': numerical,
                     'residuals_eV_per_A3': residual.tolist(),
                     'maximum_absolute_residual_eV_per_A3': float(abs(residual).max()),
                     'pass': bool(np.all(abs(residual) <= atol + rtol*abs(analytic)))})
    return {'status': 'PASS' if sum(row['pass'] for row in rows) >= 2 else 'FAIL',
            'precision': precision, 'volume_A3': volume,
            'analytic_eV_per_A3': analytic.tolist(), 'finite_strain': rows,
            'absolute_tolerance_eV_per_A3': atol, 'relative_tolerance': rtol,
            'convention': 'ASE tensile-positive Voigt xx,yy,zz,yz,xz,xy; dE/dstrain=V*stress; pressure=-trace(stress)/3',
            'scope': 'Numerical cell derivative only; no DFT stress or pressure accuracy claim'}
