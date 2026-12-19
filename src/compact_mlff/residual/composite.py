"""Same fingerprinted physics plus local residual MACE, via ASE SumCalculator."""
import copy
import json
from pathlib import Path
import time
import numpy as np
from ase.calculators.calculator import Calculator,all_changes
from ase.calculators.mixing import SumCalculator
from compact_mlff.data.split import sha256
from compact_mlff.physics.registry import create_physics
from compact_mlff.resources import gpu_session
from compact_mlff.workflow.runner import load_artifact


class PhysicalPart(Calculator):
    implemented_properties=['energy','forces']
    def __init__(self,evaluator,**kwargs):
        super().__init__(**kwargs);self.evaluator=evaluator
        self.expected=evaluator.fingerprint();self.last_wall_s=0.;self.calls=0
        self.native_parameters=copy.deepcopy(dict(evaluator.calculator.parameters)) if hasattr(evaluator,'calculator') else None

    def verify(self):
        if self.evaluator.fingerprint()!=self.expected:
            raise ValueError('Physics fingerprint changed after composition')
        if self.native_parameters is not None and dict(self.evaluator.calculator.parameters)!=self.native_parameters:
            raise ValueError('Native physical parameters changed outside the fingerprinted recipe')

    def get_property(self,name,atoms=None,allow_calculation=True):
        self.verify()
        return super().get_property(name,atoms,allow_calculation)

    def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
        super().calculate(atoms,properties,system_changes);self.verify()
        start=time.perf_counter();result=self.evaluator.evaluate(atoms)
        self.last_wall_s=time.perf_counter()-start;self.calls+=1
        self.results={'energy':result.energy_eV,'forces':result.forces_eV_per_A}


class ResidualPart(Calculator):
    implemented_properties=['energy','forces']
    def __init__(self,calculator,offset_eV_per_atom=0.,synchronize=None,**kwargs):
        super().__init__(**kwargs);self.calculator=calculator;self.offset=float(offset_eV_per_atom)
        self.synchronize=synchronize or (lambda:None);self.last_wall_s=0.;self.calls=0

    def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        a=atoms.copy();a.calc=self.calculator;self.synchronize();start=time.perf_counter()
        energy=float(a.get_potential_energy())+len(a)*self.offset;forces=a.get_forces()
        self.synchronize();self.last_wall_s=time.perf_counter()-start;self.calls+=1
        self.results={'energy':energy,'forces':forces}


class CompositeCalculator(SumCalculator):
    def __init__(self,physical,residual,use_gpu=True):
        self.physical=physical;self.residual=residual;self.use_gpu=use_gpu
        super().__init__([physical,residual])
        self.implemented_properties=['energy','forces']  # NPT is not yet verified.

    def reset(self):
        # ASE SumCalculator derives from BaseCalculator, which has no reset().
        # Numerical/timing callers must invalidate both wrapper and native caches.
        self.atoms=None;self.results={}
        self.physical.reset();self.residual.reset()
        if hasattr(self.physical.evaluator,'calculator'):
            self.physical.evaluator.calculator.reset()
        self.residual.calculator.reset()

    def get_property(self,name,atoms=None,allow_calculation=True):
        from contextlib import nullcontext
        self.physical.verify()
        with gpu_session() if self.use_gpu else nullcontext():
            return super().get_property(name,atoms,allow_calculation)

    def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
        self.physical.verify()
        super().calculate(atoms,['energy','forces'],system_changes)
        if not np.isfinite(self.results['energy']) or not np.isfinite(self.results['forces']).all():
            raise ValueError('Nonfinite composed total energy/forces')

    def component_results(self):
        return {'physics_energy_eV':float(self.physical.results['energy']),
                'residual_energy_eV':float(self.residual.results['energy']),
                'physics_forces_eV_per_A':self.physical.results['forces'].copy(),
                'residual_forces_eV_per_A':self.residual.results['forces'].copy(),
                'physics_wall_s':self.physical.last_wall_s,'residual_wall_s':self.residual.last_wall_s}


def verify_residual_artifact(artifact):
    metadata=artifact.metadata
    if artifact.backend!='mace' or metadata.get('potential_class')!='EXPLICIT_RESIDUAL_STUDENT':
        raise ValueError('A genuine local explicit-residual student is required')
    if metadata['config'].get('architecture','MACE')!='MACE' or metadata.get('long_range'):
        raise ValueError('Cannot add external physics to an internally coupled native long-range model')
    manifest=json.loads(Path(metadata['config']['manifest']).read_text())
    if manifest.get('residual')!=metadata.get('residual') or manifest['energy_gauge']!=metadata['energy_gauge']:
        raise ValueError('Residual manifest, physics or gauge changed after training')
    if manifest['files']['mace']!=metadata['training_inputs']:
        raise ValueError('Residual training input identities changed')
    recipe=metadata['residual']['physics_config']
    if sha256(recipe)!=metadata['residual']['physics_config_sha256']:
        raise ValueError('Physical deployment recipe bytes differ from subtraction recipe')
    for role in ['train','valid']:
        source=manifest['files']['mace'][role]
        if sha256(source['path'])!=source['sha256']:
            raise ValueError('Residual training/validation data changed after fitting')
    return manifest


def build_composite(artifact_path,restore_reference_gauge=True):
    artifact=load_artifact(artifact_path);verify_residual_artifact(artifact)
    evaluator=create_physics(artifact.metadata['residual']['physics_config'])
    if evaluator.fingerprint()!=artifact.metadata['residual']['physics_fingerprint']:
        raise ValueError('Deployment physics is not identical to residual-label physics')
    with gpu_session():
        import torch
        from mace.calculators import MACECalculator
        from compact_mlff.backends.les import assert_model_architecture
        student=MACECalculator(model_paths=str(artifact.model_path),device='cuda',default_dtype='float64')
        assert_model_architecture(student.models[0],{'architecture':'MACE'})
        if next(student.models[0].parameters()).device.type!='cuda':
            raise RuntimeError('Residual MACE force inference must use CUDA')
        offset=artifact.metadata['energy_gauge']['offset_eV_per_atom'] if restore_reference_gauge else 0.
        composite=CompositeCalculator(PhysicalPart(evaluator),ResidualPart(student,offset,torch.cuda.synchronize))
    return composite,artifact
