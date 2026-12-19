"""Independent E/F metrics in the original reference energy gauge."""
import numpy as np
from ase.data import chemical_symbols


def error_metrics(reference, predictions):
    if not reference or len(predictions.forces_eV_per_A)!=len(reference):
        raise ValueError('Prediction/reference count mismatch or empty evaluation')
    n=np.array([len(r.atoms) for r in reference])
    energies=np.asarray(predictions.energies_eV)
    if energies.shape!=(len(reference),):
        raise ValueError('Prediction/reference energy shape mismatch')
    de=energies-np.array([r.energy_eV for r in reference])
    df = _force_errors(reference, predictions.forces_eV_per_A)
    if not np.isfinite(de).all():
        raise ValueError('Nonfinite predictions')
    def stats(x): return {'MAE':float(np.mean(np.abs(x))),'RMSE':float(np.sqrt(np.mean(x*x)))}
    norms=np.linalg.norm(df,axis=1)
    return {'configurations':len(n),'atoms':int(n.sum()),'force_components':int(df.size),
            'energy_eV_per_configuration':stats(de),'energy_eV_per_atom':stats(de/n),
            'force_components_eV_per_A':stats(df),
            'force_vectors_eV_per_A':{'MAE':float(norms.mean()),'RMSE':float(np.sqrt(np.mean(norms**2)))}}


def _force_errors(reference, forces):
    if not reference or len(reference) != len(forces):
        raise ValueError('Prediction/reference count mismatch or empty evaluation')
    errors = []
    for record, predicted in zip(reference, forces, strict=True):
        predicted = np.asarray(predicted)
        if predicted.shape != (len(record.atoms), 3) or predicted.shape != record.forces_eV_per_A.shape:
            raise ValueError('Prediction/reference force shape mismatch')
        errors.append(predicted - record.forces_eV_per_A)
    errors = np.concatenate(errors)
    if not np.isfinite(errors).all():
        raise ValueError('Nonfinite predictions')
    return errors


def force_errors_by_element(reference, forces):
    """Compute mean and RMS vector-error norms by element, following CURATOR."""
    norms = np.linalg.norm(_force_errors(reference, forces), axis=1)
    numbers = np.concatenate([record.atoms.numbers for record in reference])
    result = {}
    for number in np.unique(numbers):
        values = norms[numbers == number]
        result[chemical_symbols[number]] = {
            'atoms': int(values.size),
            'vector_MAE_eV_per_A': float(values.mean()),
            'vector_RMSE_eV_per_A': float(np.sqrt(np.mean(values ** 2))),
        }
    return result
