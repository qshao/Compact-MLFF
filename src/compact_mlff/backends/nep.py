"""Pinned GPUMD 5.9.1 native training adapter; no autograd coupling to MACE."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from compact_mlff.resources import run_logged, training_health
from .base import CapabilityReport, TrainedModelArtifact, BackendDataPaths, assert_training_inputs

from compact_mlff.project import project_root

ROOT=project_root()
BINARY=ROOT/'vendor/GPUMD/src/nep'
GPUMD=ROOT/'vendor/GPUMD/src/gpumd'


def nep_input(config,long_range=False):
    if 'model' in config or 'charge_mode' in config:
        raise ValueError('Use version-checked long_range selector; reject unverified keyword combinations')
    values={'version':4,'type':'2 H O','cutoff':f"{config.get('cutoff_A',5.5)} 4",
            'n_max':'4 4','basis_size':'8 8','l_max':'4 0 0','neuron':config.get('neurons',32),
            'lambda_e':1,'lambda_f':1,'lambda_v':0,
            'batch':config.get('batch_size',1000),'population':config.get('population',32),
            'generation':config.get('generations',20000),'output_interval':config.get('output_interval',100),
            'seed':config.get('seed',20261115),
            'save_potential':f"{config.get('checkpoint_generations',1000)} 0 1"}
    if long_range:
        values.update(charge_mode=1,lambda_q=.1,lambda_z=0)
    return ''.join(f'{k} {v}\n' for k,v in values.items())

def verify_nep_header(model_path,long_range):
    header=Path(model_path).read_text().splitlines()[0].split()
    expected='nep4_charge1' if long_range else 'nep4'
    if header!=[expected,'2','H','O']:
        raise RuntimeError(f'Unexpected model family/species header: {header}; expected {expected} 2 H O')
    return ' '.join(header)


def create_calculator(artifact):
    """Create an isolated GPUMD calculator under the caller's GPU lease."""
    from calorine.calculators import GPUNEP

    # Calorine's default prepends an export of physical device 0. Inherit
    # the visibility mask already set by the worker holding the lease.
    calculator = GPUNEP(str(artifact.model_path), command=str(GPUMD), gpu_identifier_index=None)
    if artifact.backend == 'qnep':
        calculator.single_point_parameters += [('kspace', 'ewald')]
    return calculator


class NEPBackend:
    def check_environment(self):
        import subprocess
        from compact_mlff.data.split import sha256
        expected='11ba6fbdb4d71b2cdb351b39972fa057521585b3'
        check=subprocess.run(['git','-C',str(ROOT/'vendor/GPUMD'),'rev-parse','HEAD'],capture_output=True,text=True)
        source_ok=check.returncode==0 and check.stdout.strip()==expected
        available=BINARY.is_file() and GPUMD.is_file() and source_ok
        return CapabilityReport('nep',available,'5.9.1',
                                {'nep':str(BINARY),'gpumd':str(GPUMD),'native_charge_mode':[1,2],
                                 'source_commit':check.stdout.strip(),'source_verified':source_ok})

    def prepare_data(self,canonical_manifest,split='all'):
        from .base import training_paths
        return training_paths(canonical_manifest,'nep')

    def train(self,config,run_dir):
        manifest=json.loads(Path(config['manifest']).read_text())
        paths=self.prepare_data(manifest)
        if not self.check_environment().available:
            raise RuntimeError('Pinned GPUMD source/binaries unavailable')
        if config.get('long_range'):
            capability=json.loads((ROOT/'runs/p0/capabilities.json').read_text())['gpumd']
            from compact_mlff.data.split import sha256
            if capability['qnep']['upstream_force_energy_test']!='PASS':
                raise RuntimeError('Native qNEP runtime capability is not verified')
            if any(sha256(path)!=capability['binary_hashes'][name] for name,path in [('nep',BINARY),('gpumd',GPUMD)]):
                raise RuntimeError('Native binaries changed since qNEP capability test')
            if manifest['provenance']['total_charge_e']!=0:
                raise RuntimeError('qNEP requires verified neutral reference data')
        directory=Path(run_dir).resolve()
        directory.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(paths.train,directory/'train.xyz')
        shutil.copyfile(paths.valid,directory/'test.xyz') # Upstream test is VALIDATION only.
        assert_training_inputs(manifest,'nep',[paths.train,paths.valid])
        # Check copied bytes too, including every backend's frozen hash.
        from compact_mlff.data.split import enforce_firewall
        if paths.holdout is None:
            from compact_mlff.data.split import sha256
            for name, role in [('train.xyz','train'),('test.xyz','valid')]:
                if sha256(directory/name) != manifest['files']['nep'][role]['sha256']:
                    raise ValueError('Modified development copy')
        else:
            for files in manifest['files'].values():
                enforce_firewall([directory/'train.xyz',directory/'test.xyz'],files['test']['path'])
        (directory/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
        (directory/'nep.in').write_text(nep_input(config,config.get('long_range',False)))
        execution=run_logged([str(BINARY)],directory/'execution',cwd=directory,gpu=True,health_check=training_health)
        model=directory/'nep.txt'
        if not model.is_file(): raise RuntimeError('NEP did not save nep.txt')
        header=verify_nep_header(model,config.get('long_range',False))
        artifact=TrainedModelArtifact('qnep' if config.get('long_range') else 'nep',model,directory,
                                      {'config':config,'execution':execution,'energy_gauge':manifest['energy_gauge'],
                                       'training_inputs':manifest['files']['nep'],'model_header':header,
                                       'model_bytes':model.stat().st_size,
                                       'physical_terms':'native learned-charge Ewald plus local ML' if config.get('long_range') else 'local ML',
                                       'added_electrostatics_or_D3':False})
        (directory/'artifact.json').write_text(json.dumps(asdict(artifact),default=str,indent=2)+'\n')
        return artifact

    def predict(self,configurations,artifact):
        import numpy as np
        from .base import Predictions
        from compact_mlff.resources import gpu_session
        offset=artifact.metadata['energy_gauge']['offset_eV_per_atom']
        energies=[]; forces=[]
        with gpu_session():
            # GPUNEP temporary mode creates and cleans a fresh native run for
            # every calculation, avoiding appended outputs and mutation of the
            # completed model-training directory.
            calc = create_calculator(artifact)
            for r in configurations:
                atoms=r.atoms.copy(); atoms.calc=calc
                energies.append(atoms.get_potential_energy()+len(atoms)*offset)
                forces.append(atoms.get_forces())
        return Predictions(np.asarray(energies),forces)

    def prepare_md(self,artifact,system,protocol):
        from .base import prepare_water_md
        return prepare_water_md(artifact.backend,artifact,system,protocol)

    def run_md(self,md_job,execution_policy):
        from .base import MDReport
        from compact_mlff.evaluation.md import run_nep_md
        if execution_policy.get('max_concurrent_gpu_jobs')!=1:
            raise ValueError('Exactly one sequential GPU job required')
        report=run_nep_md(md_job.artifact,md_job.system,md_job.protocol,md_job.directory)
        return MDReport(report['status'],{'directory':str(md_job.directory)},report)
