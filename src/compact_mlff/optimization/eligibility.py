"""Deterministic hard rejections precede any accuracy/cost recommendation."""
import math
from .protocol import scientific_criteria_ready


def qualify(record,criteria):
    def result(label,reason,science='UNDETERMINED'):
        return {**record,'eligibility':label,'scientific_eligibility':science,'reason':reason}
    if not record.get('runnable'):return result('UNAVAILABLE','No verified runnable checkpoint')
    if record.get('numerical_status')=='FAIL':return result('REJECT_NUMERICAL','Actual total E/F or symmetry/PBC gate failed','FAIL')
    if record.get('numerical_status')!='PASS':return result('UNDETERMINED','Numerical qualification incomplete')
    if record.get('md_status') in ['FAIL','UNSTABLE','DOMAIN_FAILURE']:
        return result('REJECT_UNSTABLE','Dynamics failed a hard health/applicability criterion','FAIL')
    if record.get('md_status') not in ['MD_SMOKE_STABLE','NVT_STABLE']:
        return result('UNDETERMINED','MD stability evidence incomplete')
    values=[record.get('total_energy_RMSE_eV_atom'),record.get('total_force_RMSE_eV_A')]
    if any(value is None or not math.isfinite(value) or value<0 for value in values):
        return result('UNDETERMINED','Finite reconstructed total-reference metrics missing')
    if not scientific_criteria_ready(criteria):
        return result('ELIGIBLE_ENGINEERING_ONLY','Scientific thresholds/approval/matching reference missing')
    thresholds=criteria['energy_force_thresholds']
    if values[0]>thresholds['energy_RMSE_eV_atom'] or values[1]>thresholds['force_RMSE_eV_A']:
        return result('REJECT_ACCURACY','Total-reference error exceeds approved criteria','FAIL')
    drift=record.get('NVE_drift_abs_eV_atom_ps')
    if drift is None or not math.isfinite(drift) or drift<0:return result('ELIGIBLE_ENGINEERING_ONLY','Scientific drift uncertainty/evidence missing')
    if drift>criteria['NVE_scientific_drift_threshold']:
        return result('REJECT_UNSTABLE','Approved NVE drift criterion failed','FAIL')
    if record.get('property_status')!='PROPERTY_VALIDATED':
        return result('ELIGIBLE_ENGINEERING_ONLY','Independent property acceptance/convergence incomplete')
    if record.get('property_acceptance_pass') is not True:
        return result('REJECT_PROPERTY','Approved independent-property criterion failed','FAIL')
    if record.get('uncertainty_adequate') is not True or record.get('property_reference_verified') is not True:
        return result('ELIGIBLE_ENGINEERING_ONLY','Scientific uncertainty or independent reference verification incomplete')
    return result('ELIGIBLE_SCIENTIFIC','All approved numerical/accuracy/MD/property criteria met','PASS')
