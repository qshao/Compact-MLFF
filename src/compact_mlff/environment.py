"""Read-only environment inventory; CUDA verification requires GPU device access."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path


def doctor():
    result={'python':platform.python_version(),'platform':platform.platform(),
            'disk':dict(zip(['total','used','free'],shutil.disk_usage('.'))),
            'packages':{},'commands':{}}
    for package in ['torch','mace-torch','ase','numpy','calorine','pytest']:
        try: result['packages'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result['packages'][package]=None
    for name,command in {'nvidia-smi':['nvidia-smi'], 'nvcc':['nvcc','--version'],
                         'gcc':['gcc','--version']}.items():
        try:
            p=subprocess.run(command,capture_output=True,text=True)
            result['commands'][name]={'command':command,'returncode':p.returncode,
                                       'stdout':p.stdout,'stderr':p.stderr}
        except FileNotFoundError:
            result['commands'][name]={'status':'MISSING'}
    try:
        import torch
        result['cuda']={'available':torch.cuda.is_available(),'build':torch.version.cuda,
                        'devices':[{'index':i,'name':torch.cuda.get_device_name(i),
                                    'memory_bytes':torch.cuda.get_device_properties(i).total_memory,
                                    'capability':torch.cuda.get_device_capability(i)}
                                   for i in range(torch.cuda.device_count())]}
        if result['cuda']['available']:
            x=torch.arange(1024,device='cuda:0',dtype=torch.float64)
            y=(x*x).sum(); torch.cuda.synchronize()
            result['cuda']['computation_pass']=y.item()==sum(i*i for i in range(1024))
    except ImportError:
        result['cuda']={'available':False,'reason':'torch missing'}
    return result
