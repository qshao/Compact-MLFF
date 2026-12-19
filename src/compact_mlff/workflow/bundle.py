"""Copy reproducibility evidence while excluding raw/normalized DFT structures."""
import json
from pathlib import Path
import shutil
from compact_mlff.data.split import sha256
from .inventory import bundle_inventory as bundle_inventory


def copy_files(source,target,names):
    source,target=Path(source),Path(target)
    target.mkdir(parents=True,exist_ok=True)
    for name in names:
        path=source/name
        if path.is_file():shutil.copyfile(path,target/name)


def copy_md(source,target):
    source,target=Path(source),Path(target)
    copy_files(source,target,['md_report.json','md_protocol.json','md_protocol.yaml','md_report.md',
                              'energies.csv','thermo.out','rdf_smoke.json','run.in'])
    if (source/'execution').is_dir():
        copy_files(source/'execution',target/'execution',['command.json','stdout.log','progress.jsonl'])
    # Never copy model.xyz: it holds the original reference starting geometry.
    if (source/'trajectory.xyz').is_file():
        shutil.copyfile(source/'trajectory.xyz',target/'trajectory.xyz')
    elif (source/'trajectory.traj').is_file():
        from ase.io.trajectory import Trajectory
        original=source/'trajectory.traj'
        with Trajectory(original,'r') as frames, Trajectory(target/'trajectory.traj','w') as output:
            count=len(frames)
            for i in range(1,count):output.write(frames[i])
        (target/'trajectory_export.json').write_text(json.dumps({
            'source_sha256':sha256(original),'source_frames':count,'exported_frames':count-1,
            'initial_reference_frame_omitted':True,
            'labels':'Model-generated MD energies/forces, not DFT reference labels'},indent=2)+'\n')


def copy_training(artifact,target):
    source=artifact.run_dir;target=Path(target)
    copy_files(source,target,['command.json','stdout.log','progress.jsonl','nep.in','loss.out',
                              'training_config.json','planned_workload.json','cuda_memory.json','nep.restart'])
    if (source/'execution').is_dir():
        copy_files(source/'execution',target/'execution',['command.json','stdout.log','progress.jsonl'])
    for folder in ['logs','results']:
        if (source/folder).is_dir():
            shutil.copytree(source/folder,target/folder)
    checkpoints=source/'checkpoints'
    if checkpoints.is_dir():
        candidates=list(checkpoints.glob('*.pt'))
        if candidates:
            latest=max(candidates,key=lambda p:int(p.stem.rsplit('epoch-',1)[-1]))
            (target/'checkpoints').mkdir()
            shutil.copyfile(latest,target/'checkpoints'/latest.name)
            (target/'checkpoints/ROLE.json').write_text(json.dumps({
                'role':'latest optimizer checkpoint for resumption, may differ from validation-selected model',
                'file':latest.name,'sha256':sha256(latest)},indent=2)+'\n')
            selection=artifact.metadata.get('checkpoint_selection')
            if selection:
                chosen=Path(selection['checkpoint'])
                if sha256(chosen)!=selection['checkpoint_sha256']:
                    raise ValueError('Validation-selected checkpoint changed before packaging')
                if chosen!=latest:shutil.copyfile(chosen,target/'checkpoints'/chosen.name)
                (target/'checkpoints/SELECTED_ROLE.json').write_text(json.dumps({
                    'role':'validation-selected model checkpoint; distinct from latest restart state',
                    'file':chosen.name,'sha256':sha256(chosen),
                    'selection':selection},indent=2)+'\n')
