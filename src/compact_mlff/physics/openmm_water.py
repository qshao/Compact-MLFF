"""Pinned native flexible TIP3P/PME evaluator; no constraints or custom Ewald."""
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import importlib.metadata
from pathlib import Path
import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from compact_mlff.data.split import sha256
from .base import PhysicsResult, content_hash
from .water import infer_molecules, validate_molecules, validate_water, whole_positions


@dataclass(frozen=True)
class OpenMMWaterRecipe:
    adapter: str = 'openmm_flexible_tip3p_pme_v1'
    openmm_version: str = '8.4.0'
    platform: str = 'CUDA'
    precision: str = 'double'
    cutoff_A: float = 5.0
    switching_A: float = 4.0
    ewald_error_tolerance: float = 1e-8
    dispersion_correction: bool = True
    forcefield: str = 'tip3p.xml'
    constraints: bool = False
    rigid_water: bool = False
    bonded_PBC: bool = True

    def validate(self):
        if self.adapter != 'openmm_flexible_tip3p_pme_v1' or self.openmm_version != '8.4.0':
            raise ValueError('Unverified physical adapter/version')
        if self.platform not in {'CUDA', 'Reference'} or self.precision != 'double':
            raise ValueError('Only verified explicit CUDA-double or Reference-double paths allowed')
        if self.forcefield != 'tip3p.xml' or self.constraints or self.rigid_water or not self.bonded_PBC:
            raise ValueError('Require flexible native TIP3P with periodic bonds/angles and no constraints')
        if not 0 < self.switching_A < self.cutoff_A or not 0 < self.ewald_error_tolerance <= 1e-7:
            raise ValueError('Invalid cutoff/switch/PME accuracy')
        return self


class OpenMMWater:
    supported_properties = ('energy', 'forces')

    def __init__(self, recipe=None):
        self.recipe = (recipe or OpenMMWaterRecipe()).validate()
        import openmm as mm
        from openmm import app
        if importlib.metadata.version('openmm') != self.recipe.openmm_version:
            raise RuntimeError('Installed OpenMM differs from pinned physics recipe')
        library = Path(mm.version.openmm_library_path)
        self._provenance = {
            'recipe': asdict(self.recipe), 'openmm_full_version': mm.version.full_version,
            'forcefield_sha256': sha256(Path(app.__file__).parent/'data'/self.recipe.forcefield),
            'core_library_sha256': sha256(library/'libOpenMM.so'),
            'adapter_sha256': sha256(__file__),
            'topology_code_sha256': sha256(Path(__file__).with_name('water.py')),
            'topology_policy': 'Unique minimum-image O-H mapping; fixed during MD; reject ambiguous/reactive geometries',
            'image_policy': 'Reassemble molecules by minimum-image O-H vectors for PME exceptions',
            'cell_policy': 'ASE lower-triangular standard form with positions and forces rotated consistently',
            'energy_convention': 'Native MM interaction energy zero; no DFT atomic offsets or additional corrections',
            'units': {'energy': 'eV', 'forces': 'eV/angstrom'},
            'stress': 'UNSUPPORTED: no composite NPT/pressure claims',
            'mass_policy': 'Use ASE input masses in the context; no virtual sites or mass-dependent force terms',
        }
        if self.recipe.platform == 'CUDA':
            if importlib.metadata.version('openmm-cuda-12') != '8.4.0':
                raise RuntimeError('Pinned matching OpenMM CUDA12 plugin required')
            self._provenance['cuda_plugin_sha256'] = sha256(library/'plugins/libOpenMMCUDA.so')
            self._provenance['cuda_properties'] = {'Precision':'double','DeviceIndex':'0','DeterministicForces':'true'}
            self._provenance['cuda_libraries'] = {name:importlib.metadata.version(name) for name in
                ['nvidia-cuda-runtime-cu12','nvidia-cuda-nvrtc-cu12','nvidia-cuda-cupti-cu12',
                 'nvidia-cufft-cu12','nvidia-cuda-nvcc-cu12']}
        self._contexts = OrderedDict()

    def fingerprint(self):
        return content_hash(self._provenance)

    def provenance(self):
        # Return a copy so callers cannot change the fingerprint through a view.
        import copy
        return copy.deepcopy(self._provenance)

    def capability_report(self):
        import openmm as mm
        return {'adapter':self.recipe.adapter, 'platform':self.recipe.platform,
                'available':self.recipe.platform in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())],
                'supported_properties':list(self.supported_properties),'fingerprint':self.fingerprint()}

    def _context(self, atoms, molecules):
        import openmm as mm
        from openmm import app, unit
        cell, rotation = atoms.cell.standard_form('lower')
        heights = 1/np.linalg.norm(np.linalg.inv(cell.array), axis=0)
        if np.min(heights) <= 2*self.recipe.cutoff_A:
            raise ValueError('Physical nonbonded cutoff must be below half every cell plane height')
        order = np.array([i for group in molecules for i in group], dtype=int)
        key = content_hash({'numbers':atoms.numbers.tolist(),'molecules':molecules,
                            'cell':cell.array.tolist(),'masses':atoms.get_masses().tolist()})
        if key in self._contexts:
            self._contexts.move_to_end(key)
            return self._contexts[key], rotation, order
        topology = app.Topology(); chain = topology.addChain()
        for _ in molecules:
            residue = topology.addResidue('HOH', chain)
            o = topology.addAtom('O', app.element.oxygen, residue)
            h1 = topology.addAtom('H1', app.element.hydrogen, residue)
            h2 = topology.addAtom('H2', app.element.hydrogen, residue)
            topology.addBond(o,h1); topology.addBond(o,h2)
        topology.setPeriodicBoxVectors(cell.array*.1*unit.nanometer)
        system = app.ForceField(self.recipe.forcefield).createSystem(
            topology, nonbondedMethod=app.PME, nonbondedCutoff=self.recipe.cutoff_A*.1*unit.nanometer,
            constraints=None, rigidWater=False, removeCMMotion=False,
            ewaldErrorTolerance=self.recipe.ewald_error_tolerance)
        if system.getNumConstraints() != 0:
            raise RuntimeError('Rigid/constraint baseline is not compatible with flexible residual labels')
        charges = []
        for i, force in enumerate(system.getForces()):
            force.setForceGroup(i)
            if isinstance(force,(mm.HarmonicBondForce,mm.HarmonicAngleForce)):
                force.setUsesPeriodicBoundaryConditions(True)
            if isinstance(force,mm.NonbondedForce):
                force.setUseSwitchingFunction(True)
                force.setSwitchingDistance(self.recipe.switching_A*.1*unit.nanometer)
                force.setUseDispersionCorrection(self.recipe.dispersion_correction)
                charges = [float(force.getParticleParameters(j)[0].value_in_unit(unit.elementary_charge)) for j in range(len(atoms))]
        if not charges or abs(sum(charges)) > 1e-10:
            raise ValueError('Physical topology is not neutral')
        for j,index in enumerate(order):
            system.setParticleMass(j, float(atoms.get_masses()[index])*unit.dalton)
        integrator = mm.VerletIntegrator(.00025*unit.picosecond)  # Context only; never steps.
        platform = mm.Platform.getPlatformByName(self.recipe.platform)
        properties = self._provenance.get('cuda_properties', {})
        context = mm.Context(system, integrator, platform, properties)
        payload = (context,integrator,system)
        self._contexts[key] = payload
        while len(self._contexts) > 2:
            self._contexts.popitem(last=False)
        return payload, rotation, order

    def evaluate(self, atoms, molecules=None):
        import openmm as mm
        from openmm import unit
        validate_water(atoms)
        molecules = infer_molecules(atoms) if molecules is None else tuple(map(tuple,molecules))
        validate_molecules(atoms,molecules)
        if self.recipe.platform == "CUDA":
            from compact_mlff.resources import gpu_session
        with gpu_session() if self.recipe.platform == 'CUDA' else nullcontext():
            (context, _, system), rotation, order = self._context(atoms,molecules)
            context.setPositions((whole_positions(atoms,molecules)@rotation.T)[order]*.1*unit.nanometer)
            state = context.getState(getEnergy=True,getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)*units.kJ/units.mol
            forces_mm = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            forces = np.empty_like(forces_mm)
            forces[order] = (forces_mm@rotation)*(.1*units.kJ/units.mol)
            result = PhysicsResult(float(energy),forces,{'fingerprint':self.fingerprint(),
                'topology_sha256':content_hash(molecules),'molecules':molecules,
                'constraints':system.getNumConstraints(),'platform':context.getPlatform().getName()})
            return result.validate(atoms)

    def close(self):
        self._contexts.clear()


class OpenMMWaterCalculator(Calculator):
    implemented_properties = ['energy','forces']

    def __init__(self, evaluator, atoms, **kwargs):
        super().__init__(**kwargs)
        self.evaluator = evaluator
        self.molecules = infer_molecules(atoms)
        self._numbers = atoms.numbers.copy()
        self.physics_fingerprint = evaluator.fingerprint()

    def calculate(self, atoms=None, properties=('energy','forces'), system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        if not np.array_equal(atoms.numbers,self._numbers) or self.evaluator.fingerprint()!=self.physics_fingerprint:
            raise ValueError('Physics fingerprint or molecular atom ordering changed')
        result = self.evaluator.evaluate(atoms,self.molecules)
        self.results={'energy':result.energy_eV,'forces':result.forces_eV_per_A}
