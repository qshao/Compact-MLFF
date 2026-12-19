"""NVE drift with autocorrelation-aware, explicitly exploratory uncertainty."""
import numpy as np
from scipy.stats import t as student_t


def energy_trace(time_fs, potential, kinetic, natoms, *, minimum_samples=2):
    """Return strictly ordered times in ps and total energy in eV."""
    time = np.asarray(time_fs, dtype=float) / 1000
    potential = np.asarray(potential, dtype=float)
    kinetic = np.asarray(kinetic, dtype=float)
    if (time.ndim != 1 or time.size < minimum_samples or potential.shape != time.shape
            or kinetic.shape != time.shape or not np.isfinite(natoms) or natoms <= 0):
        raise ValueError('Invalid MD energy/time trace dimensions or atom count')
    energy = potential + kinetic
    if not np.isfinite(time).all() or not np.isfinite(energy).all():
        raise ValueError('Finite NVE energy/time samples required')
    if np.any(np.diff(time) <= 0):
        raise ValueError('NVE time must strictly increase')
    return time, energy


def drift_uncertainty(time_fs,potential,kinetic,natoms):
    time, total = energy_trace(time_fs, potential, kinetic, natoms, minimum_samples=10)
    energy = total / natoms
    design=np.column_stack([np.ones(len(time)),time-time.mean()])
    inverse=np.linalg.inv(design.T@design);beta=inverse@design.T@energy
    residual=energy-design@beta;scores=design*residual[:,None]
    lag=max(1,int(round(len(time)**(1/3))))
    estimates=[]
    for window in [lag,min(2*lag,len(time)-2)]:
        covariance=scores.T@scores
        for k in range(1,window+1):
            cross=scores[k:].T@scores[:-k]
            covariance+=(1-k/(window+1))*(cross+cross.T)
        sandwich=inverse@covariance@inverse*len(time)/(len(time)-2)
        se=float(np.sqrt(max(0.,sandwich[1,1])))
        width=float(student_t.ppf(.975,len(time)-2)*se)
        estimates.append({'lag_samples':window,'standard_error_eV_atom_ps':se,
                          'CI95_eV_atom_ps':[float(beta[1]-width),float(beta[1]+width)]})
    return {'drift_eV_per_atom_per_ps':float(beta[1]),'samples':len(time),
        'measured_span_ps':float(time[-1]-time[0]),'first_sample_time_fs':float(time[0]*1000),
        'last_sample_time_fs':float(time[-1]*1000),
        'max_total_energy_excursion_eV_per_atom':float(np.max(abs(energy-energy[0]))),
        'uncertainty_estimates':estimates,
        'uncertainty_method':'Linear total-energy trend, Newey-West Bartlett HAC covariance, cube-root-N lag and doubled-lag sensitivity; Student-t approximate95% intervals',
        'uncertainty_scope':'Short correlated NVE trace, exploratory numerical drift only. Intervals are asymptotic and do not establish thermodynamic accuracy or convergence.'}
