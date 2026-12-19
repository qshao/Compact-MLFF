"""Descriptive train/validation error diagnostics; never energy corrections."""
import numpy as np


def energy_bias(reference_eV, predicted_eV, atom_counts):
    reference = np.asarray(reference_eV, dtype=float)
    predicted = np.asarray(predicted_eV, dtype=float)
    counts = np.asarray(atom_counts)
    if (reference.ndim != 1 or not reference.size or predicted.shape != reference.shape
            or counts.shape != reference.shape or not np.isfinite(counts).all()
            or np.any(counts <= 0) or np.any(counts != counts.astype(int))):
        raise ValueError('Aligned energies and positive integer atom counts required')
    error = predicted - reference
    if not np.isfinite(reference).all() or not np.isfinite(predicted).all():
        raise ValueError('Finite reference and predicted energies required')
    result = {}
    for name, values in [('eV_per_configuration', error), ('meV_per_atom', error / counts * 1000)]:
        mean = float(values.mean())
        centered = float(np.sqrt(np.mean((values - mean) ** 2)))
        rmse = float(np.sqrt(np.mean(values ** 2)))
        result[name] = dict(signed_mean_prediction_minus_reference=mean,
                            RMSE=rmse, MAE=float(np.abs(values).mean()),
                            centered_RMS_diagnostic_only=centered,
                            bias_squared_fraction_of_MSE=mean ** 2 / rmse ** 2 if rmse else None)
    return dict(configurations=len(error), metrics=result,
                offset_applied=False, scope='TRAIN_VALID_DIAGNOSTIC_ONLY; centered RMS is not corrected accuracy')


def force_subsets(reference, predicted):
    reference = np.asarray(reference, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (reference.shape != predicted.shape or reference.ndim != 3 or reference.shape[-1] != 3
            or not reference.size or not np.isfinite(reference).all() or not np.isfinite(predicted).all()):
        raise ValueError('Aligned finite frame/atom/Cartesian forces required')
    norms = np.linalg.norm(reference, axis=-1)
    delta = predicted - reference
    rows = []
    # Prespecified reference-force strata; all atoms accounted for, no filtering.
    for low, high in [(0, 1), (1, 5), (5, 10), (10, np.inf)]:
        mask = (norms >= low) & (norms < high)
        values = delta[mask]
        rows.append(dict(reference_force_norm_lower_eV_A=low,
                         reference_force_norm_upper_exclusive_eV_A=high if np.isfinite(high) else None,
                         atoms=int(mask.sum()), components=int(values.size),
                         component_RMSE_meV_A=float(np.sqrt(np.mean(values ** 2)) * 1000) if values.size else None,
                         component_MAE_meV_A=float(np.abs(values).mean() * 1000) if values.size else None))
    return rows


def ensemble_disagreement(energies, forces):
    """Per-frame seed spread using CURATOR's mean Cartesian force variance."""
    energies = np.asarray(energies, dtype=float)
    forces = np.asarray(forces, dtype=float)
    if (energies.ndim != 2 or energies.shape[0] < 2 or not energies.shape[1]
            or forces.ndim != 4 or forces.shape[:2] != energies.shape
            or not forces.shape[2] or forces.shape[3] != 3
            or not np.isfinite(energies).all() or not np.isfinite(forces).all()):
        raise ValueError('Expected finite aligned energies and forces from at least two models')
    energy_sd = energies.std(axis=0, ddof=1) / forces.shape[2]
    force_sd = np.sqrt(forces.var(axis=0, ddof=1).mean(axis=(1, 2)))
    return energy_sd, force_sd
