"""Pinned MACE 0.3.17 upstream CLI/calculator adapter."""
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
from compact_mlff.resources import run_logged, training_health
from .base import CapabilityReport, TrainedModelArtifact, Predictions, BackendDataPaths, assert_training_inputs


def training_command(train,valid,run_dir,config):
    run=Path(run_dir).resolve()
    architecture=config.get('architecture','MACE')
    if architecture not in {'MACE','MACELES'}:raise ValueError('Unsupported MACE architecture')
    command=[sys.executable,'-m','compact_mlff.backends.mace_entry',
            '--name','water','--train_file',str(Path(train).resolve()),
            '--valid_file',str(Path(valid).resolve()),
            '--energy_key','energy','--forces_key','force',
            '--E0s','{1: 0.0, 8: 0.0}',
            '--model',architecture,'--num_interactions','2','--num_channels',str(config.get('channels',32)),
            '--max_L','0','--correlation','3','--r_max',str(config.get('cutoff_A',5.5)),
            '--batch_size',str(config.get('batch_size',4)),'--valid_batch_size','4',
            '--max_num_epochs',str(config.get('epochs',100)),
            '--patience',str(config.get('patience',30)),'--eval_interval','1',
            '--energy_weight','10','--forces_weight','1000','--loss','weighted',
            '--default_dtype','float64','--device','cuda','--seed',str(config.get('seed',20261115)),
            '--num_workers','0','--model_dir',str(run/'models'),'--checkpoints_dir',str(run/'checkpoints'),
            '--log_dir',str(run/'logs'),'--results_dir',str(run/'results'), '--plot','False',
            '--save_all_checkpoints', '--save_cpu']
    if architecture=='MACELES':
        from .les import verify_les_arguments
        arguments=verify_les_arguments(config['les_arguments'])
        command+=['--les_arguments',arguments['path']]
    return command


def export_validation_selected_model(run_dir,template_model,output):
    """Retain restart checkpoints while selecting the minimum validation loss.

    Upstream load_latest exports the last epoch when save_all_checkpoints is
    enabled. Its per-epoch eval records and checkpoint weights preserve the
    validation selection independently of that latest-model export.
    """
    import torch
    from compact_mlff.data.split import sha256
    run=Path(run_dir);rows=[]
    for path in sorted((run/'results').glob('*_train.txt')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    evaluations=[row for row in rows if row.get('mode')=='eval' and isinstance(row.get('epoch'),int)]
    if not evaluations or {row.get('head') for row in evaluations}!={'Default'}:
        raise ValueError('Expected one verified validation head with per-epoch metrics')
    if not all(np.isfinite(row['loss']) for row in evaluations):
        raise ValueError('Nonfinite validation selection loss')
    chosen=min(evaluations,key=lambda row:(row['loss'],row['epoch']))
    checkpoints=list((run/'checkpoints').glob(f'*_epoch-{chosen["epoch"]}.pt'))
    if len(checkpoints)!=1:raise ValueError('Ambiguous or missing validation-selected checkpoint')
    checkpoint=checkpoints[0]
    model=torch.load(template_model,map_location='cpu',weights_only=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Nonfinite selected model weights')
    model.load_state_dict(state,strict=True)
    output=Path(output)
    with output.open('xb') as handle:torch.save(model,handle)
    return {'rule':'minimum upstream validation loss; earliest epoch breaks ties',
            'epoch':chosen['epoch'],'validation_loss':chosen['loss'],
            'validation_metrics':chosen,'checkpoint':str(checkpoint.resolve()),
            'checkpoint_sha256':sha256(checkpoint),'template_model_sha256':sha256(template_model),
            'final_holdout_used':False}

class MACEBackend:
    def check_environment(self):
        import torch
        version=importlib.metadata.version('mace-torch')
        return CapabilityReport('mace',version=='0.3.17' and torch.cuda.is_available(),version,
                                {'cuda':torch.cuda.is_available(),'long_range':'MACELES optional pinned dependency; actual runtime proof is recorded separately'})

    def prepare_data(self,canonical_manifest,split='all'):
        from .base import training_paths
        return training_paths(canonical_manifest,'mace')

    def train(self,config,run_dir):
        manifest=json.loads(Path(config['manifest']).read_text())
        if manifest.get('residual') and config.get('architecture','MACE')!='MACE':
            raise ValueError('Explicit residual students must be local MACE; native long-range heads would duplicate physics')
        paths=self.prepare_data(manifest)
        if not self.check_environment().available: raise RuntimeError('Pinned MACE CUDA environment unavailable')
        les_metadata={}
        if config.get('architecture')=='MACELES':
            from .les import check_les_environment,verify_les_arguments
            les_metadata={'environment':check_les_environment(),
                          **verify_les_arguments(config['les_arguments'])}
        command=training_command(paths.train,paths.valid,run_dir,config)
        record=run_logged(command,run_dir,gpu=True,health_check=training_health)
        models=[p for p in (Path(run_dir)/'models').glob('*.model') if not p.name.endswith('_compiled.model')]
        if len(models)!=1: raise RuntimeError(f'Expected one selected model, got {models}')
        selected=Path(run_dir)/'models/water_validation_selected.model'
        selection=export_validation_selected_model(run_dir,models[0],selected)
        artifact=TrainedModelArtifact('mace',selected.resolve(),Path(run_dir).resolve(),
                                      {'config':config,'execution':record,'energy_gauge':manifest['energy_gauge'],
                                       'training_inputs':manifest['files']['mace'],
                                       'checkpoint_selection':selection,
                                       'cuda_memory':json.loads((Path(run_dir)/'cuda_memory.json').read_text()),
                                       'model_bytes':selected.stat().st_size,
                                       'model_family':'mace_les' if les_metadata else 'mace',
                                       'long_range':les_metadata})
        if manifest.get('residual'):
            artifact.metadata.update(potential_class='EXPLICIT_RESIDUAL_STUDENT',
                                     residual=manifest['residual'],
                                     parent_manifest_sha256=manifest['parent_manifest_sha256'])
        (Path(run_dir)/'artifact.json').write_text(json.dumps(asdict(artifact),default=str,indent=2)+'\n')
        return artifact

    def predict(self,configurations,artifact):
        from mace.calculators import MACECalculator
        import torch
        from compact_mlff.resources import gpu_session
        offset=artifact.metadata['energy_gauge']['offset_eV_per_atom']
        energies=[]; forces=[]
        with gpu_session():
            calc=MACECalculator(model_paths=str(artifact.model_path),device='cuda',default_dtype='float64')
            from .les import assert_model_architecture
            assert_model_architecture(calc.models[0],artifact.metadata['config'])
            if artifact.metadata['config'].get('architecture')=='MACELES':
                from .les import check_les_environment
                check_les_environment()
            if next(calc.models[0].parameters()).device.type!='cuda':
                raise RuntimeError('GPU force inference required')
            for record in configurations:
                atoms=record.atoms.copy(); atoms.calc=calc
                energies.append(atoms.get_potential_energy()+len(atoms)*offset)
                forces.append(atoms.get_forces())
            torch.cuda.synchronize()
        return Predictions(np.asarray(energies),forces)

    def prepare_md(self,artifact,system,protocol):
        from .base import prepare_water_md
        return prepare_water_md(artifact.backend,artifact,system,protocol)

    def run_md(self,md_job,execution_policy):
        from .base import MDReport
        from compact_mlff.evaluation.md import run_mace_md
        if execution_policy.get('max_concurrent_gpu_jobs')!=1:
            raise ValueError('Exactly one sequential GPU job required')
        report=run_mace_md(md_job.artifact,md_job.system,md_job.protocol,md_job.directory)
        return MDReport(report['status'],{'directory':str(md_job.directory)},report)
