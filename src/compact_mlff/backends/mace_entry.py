"""Call the unchanged upstream MACE CLI and record CUDA allocator high-water marks."""
import json
from pathlib import Path
import time
import torch
from mace.cli.run_train import main as upstream_main


def main():
    if not torch.cuda.is_available():raise RuntimeError('MACE training requires visible CUDA')
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter();status='FAIL'
    try:
        upstream_main()
        status='PASS'
    finally:
        torch.cuda.synchronize()
        report={'status':status,'elapsed_s':time.perf_counter()-start,
                'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
                'cuda_runtime':torch.version.cuda,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'scope':'PyTorch CUDA allocator, distinct from whole-device sampled VRAM'}
        Path('cuda_memory.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
