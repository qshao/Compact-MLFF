"""Native topology-free D3(0) baseline with explicit CP2K revPBE0 parameters."""
from dataclasses import asdict,dataclass
import importlib.metadata
from pathlib import Path
import numpy as np
from .base import PhysicsResult,content_hash
from .water import validate_water
from compact_mlff.data.split import sha256


@dataclass(frozen=True)
class D3Recipe:
    adapter: str = 'sdftd3_zero_revpbe0_v1'
    version: str = '1.7.0'
    method: str = 'revpbe0'
    damping: str = 'd3zero'
    s6: float = 1.0
    rs6: float = .949
    s8: float = .792
    rs8: float = 1.0
    alp: float = 14.0
    s9: float = 0.0
    cutoff_A: float = 30.0
    cn_cutoff_A: float = 20.0
    switching_width_A: float = 1.0

    def validate(self):
        if self.adapter!='sdftd3_zero_revpbe0_v1' or self.version!='1.7.0':
            raise ValueError('Unreviewed physical evaluator/version')
        if self.method!='revpbe0' or self.damping!='d3zero':
            raise ValueError('Reference-compatible functional/damping must be explicit')
        if (self.s6,self.rs6,self.s8,self.rs8,self.alp,self.s9)!=(1.,.949,.792,1.,14.,0.):
            raise ValueError('Use the reviewed CP2K revPBE0 zero-damping parameters, ATM disabled')
        if not 0<self.switching_width_A<self.cn_cutoff_A<=self.cutoff_A:
            raise ValueError('Invalid native dispersion cutoff/smoothing recipe')
        return self


class D3Physics:
    supported_properties=('energy','forces')

    def __init__(self,recipe=None):
        import dftd3
        from dftd3.ase import DFTD3
        from dftd3.library import get_api_version
        self.recipe=(recipe or D3Recipe()).validate()
        if importlib.metadata.version('dftd3')!=self.recipe.version:
            raise RuntimeError('Pinned s-dftd3 version required')
        root=Path(dftd3.__file__).parent
        native=sorted(root.glob('*.so'))
        if not native:raise RuntimeError('Native s-dftd3 library missing')
        self._provenance={'recipe':asdict(self.recipe),'API_version':get_api_version(),
            'native_libraries':{p.name:sha256(p) for p in native},
            'ase_adapter_sha256':sha256(root/'ase.py'),'interface_sha256':sha256(root/'interface.py'),
            'adapter_sha256':sha256(__file__),'platform':'CPU native Fortran; composite ML component uses CUDA',
            'parameter_source':'Official CP2K support/v4.1 qs_dispersion_pairpot.F and current qs_dispersion_utils.F agree: s6=1,sr6=.949,s8=.792',
            'reference_relation':'Reference is CP2K revPBE0/D3(0). Chosen cutoff/smoothing/CN sum is explicit; original CP2K long-range correction is not claimed bit-identical. Targets are total reference MINUS this selected baseline, not a claimed exact dispersion-free DFT dataset.',
            'topology':'None; atom-order and molecule assignment independent',
            'PBC':'Native three-dimensional periodic image summation, smooth finite pair cutoff; no extra electrostatics/LES/qNEP',
            'units':{'energy':'eV','forces':'eV/angstrom'},'stress':'Not exposed until independently checked',
            'license':'LGPL-3.0-or-later; dependency kept external'}
        params={key:getattr(self.recipe,key) for key in ['s6','rs6','s8','rs8','alp','s9']}
        self.calculator=DFTD3(method='revpbe0',damping='d3zero',params_tweaks=params,
            realspace_cutoff={'disp2':self.recipe.cutoff_A,'disp3':self.recipe.cn_cutoff_A,
              'cn':self.recipe.cn_cutoff_A,'width2':self.recipe.switching_width_A,
              'width3':self.recipe.switching_width_A})

    def fingerprint(self):return content_hash(self._provenance)

    def provenance(self):
        import copy
        return copy.deepcopy(self._provenance)

    def capability_report(self):
        return {'adapter':self.recipe.adapter,'available':True,'platform':'CPU',
                'fingerprint':self.fingerprint(),'supported_properties':list(self.supported_properties)}

    def evaluate(self,atoms):
        validate_water(atoms)
        a=atoms.copy();a.calc=self.calculator
        energy=float(a.get_potential_energy());forces=a.get_forces()
        return PhysicsResult(energy,np.asarray(forces),{'fingerprint':self.fingerprint(),
            'platform':'CPU','topology_required':False}).validate(atoms)

    def close(self):self.calculator.reset()
