"""Best-effort process observations for the local command runner."""

import shutil
import subprocess
import time
from pathlib import Path


def _process_fields(pid):
    fields = {}
    for leaf in ('status', 'stat', 'io'):
        try:
            value = Path(f'/proc/{pid}/{leaf}').read_text()
            if leaf == 'status':
                keys = {'State', 'VmRSS', 'VmHWM', 'Threads'}
                value = '\n'.join(line for line in value.splitlines() if line.split(':', 1)[0] in keys)
        except OSError:
            value = None
        fields['process_' + leaf] = value
    return fields


def _latest_checkpoint(workdir):
    checkpoints = []
    for folder in (workdir, workdir / 'checkpoints'):
        try:
            for path in folder.iterdir():
                if path.suffix in {'.pt', '.restart'} and path.is_file():
                    try:
                        checkpoints.append((path.stat().st_mtime, path))
                    except FileNotFoundError:
                        # A trainer may atomically replace or prune checkpoints.
                        continue
        except FileNotFoundError:
            continue
    if not checkpoints:
        return None
    modified, path = max(checkpoints, key=lambda item: item[0])
    return {'path': str(path), 'mtime': modified}


def collect_progress(process, log, workdir, started, timestamp, *, stall_review_minutes, gpu):
    metadata = log.stat()
    sample = {
        'utc': timestamp,
        'elapsed_s': time.monotonic() - started,
        'pid': process.pid,
        'returncode': process.poll(),
        'log_bytes': metadata.st_size,
        'log_modified': metadata.st_mtime,
        'disk_free_bytes': shutil.disk_usage(log.parent).free,
        'stall_review_required': time.time() - metadata.st_mtime > stall_review_minutes * 60,
        'stall_policy': 'Review activity, I/O and checkpoints; no elapsed-time termination',
        **_process_fields(process.pid),
    }
    checkpoint = _latest_checkpoint(workdir)
    if checkpoint is not None:
        sample['latest_checkpoint'] = checkpoint
    if gpu:
        try:
            query = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total',
                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
            sample.update(gpu_csv=query.stdout.strip(), gpu_query_returncode=query.returncode)
        except (OSError, subprocess.TimeoutExpired) as error:
            sample.update(gpu_csv='', gpu_query_returncode=None, gpu_query_error=str(error))
    return sample
