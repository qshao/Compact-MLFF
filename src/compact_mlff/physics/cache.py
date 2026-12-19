"""Content-addressed physical results; geometry and full physics define identity."""
import hashlib,json
from pathlib import Path
import numpy as np
from .base import PhysicsResult
from .water import validate_water


def structure_hash(atoms):
    digest=hashlib.sha256()
    for array,dtype in [(atoms.numbers,'<i8'),(atoms.positions,'<f8'),
                        (atoms.cell.array,'<f8'),(atoms.pbc,'u1')]:
        digest.update(np.asarray(array,dtype=dtype).tobytes())
    return digest.hexdigest()


def payload_hash(energy,forces):
    return hashlib.sha256(np.asarray([energy],dtype='<f8').tobytes()+
                          np.asarray(forces,dtype='<f8').tobytes()).hexdigest()


class PhysicsCache:
    def __init__(self,directory,evaluator):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.evaluator=evaluator;self.fingerprint=evaluator.fingerprint()
        self.hits=self.misses=0

    def get(self,atoms):
        validate_water(atoms)
        if self.evaluator.fingerprint()!=self.fingerprint:
            raise ValueError('Physics fingerprint changed after cache initialization')
        geometry=structure_hash(atoms);path=self.directory/f'{geometry}.{self.fingerprint}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                meta=json.loads(str(data['metadata']));energy=float(data['energy_eV']);forces=data['forces_eV_per_A'].copy()
            if meta['physics_fingerprint']!=self.fingerprint or meta['structure_sha256']!=geometry:
                raise ValueError('Cached physics fingerprint/geometry mismatch')
            if meta['units']!=['eV','eV/angstrom'] or meta['payload_sha256']!=payload_hash(energy,forces):
                raise ValueError('Cached physical payload/units corrupted')
            self.hits+=1
            return PhysicsResult(energy,forces,meta).validate(atoms)
        result=self.evaluator.evaluate(atoms).validate(atoms)
        meta={'physics_fingerprint':self.fingerprint,'structure_sha256':geometry,
              'units':['eV','eV/angstrom'],'payload_sha256':payload_hash(result.energy_eV,result.forces_eV_per_A)}
        with path.open('xb') as handle:
            np.savez_compressed(handle,energy_eV=result.energy_eV,forces_eV_per_A=result.forces_eV_per_A,
                                metadata=np.asarray(json.dumps(meta,sort_keys=True)))
        path.chmod(0o444);self.misses+=1
        return result
