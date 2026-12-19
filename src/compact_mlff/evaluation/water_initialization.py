"""Model-independent initial coordinates; never new DFT reference labels."""
import numpy as np
from ase.geometry import find_mic
from compact_mlff.physics.water import infer_molecules


def prepare_water_geometry(initial,preparation):
    if preparation['method']!='ase_H2O_intramolecular_template_v1':raise ValueError('Unknown initial geometry preparation')
    length=float(preparation['OH_distance_A']);angle=float(preparation['HOH_angle_deg'])
    if not np.isfinite([length,angle]).all() or length<=0 or not 0<angle<180:
        raise ValueError('Finite positive water geometry required')
    atoms=initial.copy();molecules=infer_molecules(atoms);half=np.deg2rad(angle/2)
    for oxygen,h1,h2 in molecules:
        vectors,_=find_mic(atoms.positions[[h1,h2]]-atoms.positions[oxygen],atoms.cell,pbc=atoms.pbc)
        sizes=np.linalg.norm(vectors,axis=1)
        if np.any(sizes<=1e-12):raise ValueError('Degenerate source OH geometry')
        unit=vectors/sizes[:,None];bisector=unit.sum(axis=0);difference=unit[0]-unit[1]
        if min(np.linalg.norm(bisector),np.linalg.norm(difference))<=1e-12:raise ValueError('Degenerate water orientation')
        bisector/=np.linalg.norm(bisector);difference/=np.linalg.norm(difference)
        atoms.positions[h1]=atoms.positions[oxygen]+length*(np.cos(half)*bisector+np.sin(half)*difference)
        atoms.positions[h2]=atoms.positions[oxygen]+length*(np.cos(half)*bisector-np.sin(half)*difference)
    # Original reference labels apply only to the original coordinates.
    atoms.calc=None
    for key in ['force','forces','energy','energies']:atoms.arrays.pop(key,None)
    atoms.info={'p6_initial_geometry':'DERIVED_UNLABELED_MD_STATE','preparation_method':preparation['method']}
    return atoms
