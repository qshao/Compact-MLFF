"""Sequential GPU execution, persistent evidence, and scientific-state monitoring."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from compact_mlff.execution_monitor import collect_progress
from compact_mlff.project import project_root

_PROJECT_ROOT = project_root()
_GPU_LOCK = _PROJECT_ROOT / 'runs/gpu.lock'
_GPU_THREAD_LOCK = threading.RLock()
_GPU_FD = None
_GPU_ASSIGNMENT = None
_ACTIVE_GPU_LEASE = None
_GPU_FD_ENV = 'COMPACT_MLFF_GPU_LOCK_FD'


def utc():
    return datetime.now(timezone.utc).isoformat()


def gpu_inventory():
    result = subprocess.run([
        'nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used',
        '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    rows = []
    for line in result.stdout.splitlines():
        index, uuid, name, total, used = map(str.strip, line.split(','))
        rows.append(dict(index=int(index), uuid=uuid, name=name,
                         memory_total_MiB=int(total), memory_used_MiB=int(used)))
    return rows


def gpu_lease_path(index):
    return _PROJECT_ROOT / ('runs/gpu.lock' if index == 0 else 'runs/gpu1.lock')


def _lease_for_visibility(visible):
    if _GPU_LOCK not in (gpu_lease_path(0), gpu_lease_path(1)):
        return _GPU_LOCK
    if _GPU_ASSIGNMENT == (visible, _GPU_LOCK):
        return _GPU_LOCK
    if visible in ('0', '1'):
        return gpu_lease_path(int(visible))
    if visible.startswith('GPU-'):
        matches = [row['index'] for row in gpu_inventory() if row['uuid'] == visible]
        if len(matches) == 1 and matches[0] in (0, 1):
            return gpu_lease_path(matches[0])
    raise ValueError('Select exactly one verified GPU index or UUID for the GPU lease')


@contextmanager
def gpu_session():
    """Serialize GPU work, including nested adapters and their child processes.

    A runner passes its locked file descriptor to its child. The child verifies
    the descriptor's inode and borrows that same open description; it never
    unlocks its parent's lease. Ordinary unrelated processes acquire a new lock.
    """
    global _GPU_FD, _ACTIVE_GPU_LEASE
    with _GPU_THREAD_LOCK:
        visible = os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
        if _GPU_FD is not None:
            if _ACTIVE_GPU_LEASE[0] != visible:
                raise ValueError('Cannot change CUDA visibility while a GPU lease is held')
            yield _GPU_FD
            return
        lock = _lease_for_visibility(visible)
        lock.parent.mkdir(parents=True, exist_ok=True)
        handle = None
        inherited = os.environ.get(_GPU_FD_ENV)
        fd = None
        if inherited is not None:
            try:
                candidate = int(inherited)
                a, b = os.fstat(candidate), lock.stat()
                if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fd = candidate
            except (ValueError, OSError):
                pass
        if fd is None:
            handle = lock.open('a')
            fd = handle.fileno()
            fcntl.flock(fd, fcntl.LOCK_EX)
        _GPU_FD = fd
        _ACTIVE_GPU_LEASE = (visible, lock)
        try:
            yield fd
        finally:
            _GPU_FD = None
            _ACTIVE_GPU_LEASE = None
            if handle is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
                handle.close()


def run_logged(command, run_dir, cwd=None, gpu=False, env=None,
               stall_review_minutes=30, health_check=None, poll_interval_seconds=10):
    """Run an inspected command once, preserving logs and terminal failures.

    health_check(workdir) may reject a nonfinite or unsafe scientific state.
    Such a rejection terminates the child gracefully and remains a failed run.
    Time without stdout only requests stall review; elapsed time never kills it.
    """
    if poll_interval_seconds <= 0 or stall_review_minutes <= 0:
        raise ValueError('Monitoring intervals must be positive')
    if gpu:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
        if (env or {}).get('CUDA_VISIBLE_DEVICES', visible) != visible:
            raise ValueError('GPU subprocess visibility differs from the active lease configuration')
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', visible)
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    workdir = Path(cwd).resolve() if cwd else directory
    effective_env = {**os.environ, **(env or {})}
    effective_env.setdefault('COMPACT_MLFF_ROOT',str(_PROJECT_ROOT))
    record = {
        'command': list(map(str, command)), 'cwd': str(workdir),
        'started_utc': utc(), 'gpu': gpu, 'status': 'WAITING_FOR_GPU' if gpu else 'RUNNING',
        'environment_overrides': env or {},
        'runtime_environment': {key: effective_env.get(key) for key in
                                ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
                                 'OPENBLAS_NUM_THREADS', 'CUDA_CACHE_PATH', 'COMPACT_MLFF_ROOT']},
    }
    record_path = directory / 'command.json'
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    process = None
    failure = None
    with gpu_session() if gpu else nullcontext(None) as gpu_fd:
        start = time.monotonic()
        record.update(status='RUNNING', execution_started_utc=utc())
        if gpu_fd is not None:
            effective_env[_GPU_FD_ENV] = str(gpu_fd)
        try:
            with (directory / 'stdout.log').open('w') as log:
                process = subprocess.Popen(
                    command, cwd=workdir, stdout=log, stderr=subprocess.STDOUT,
                    env=effective_env, pass_fds=(() if gpu_fd is None else (gpu_fd,)))
                record['pid'] = process.pid
                record_path.write_text(json.dumps(record, indent=2) + '\n')
                with (directory / 'progress.jsonl').open('a') as progress:
                    while True:
                        if health_check is not None:
                            health_check(workdir)
                        sample = collect_progress(
                            process, directory / 'stdout.log', workdir, start, utc(),
                            stall_review_minutes=stall_review_minutes, gpu=gpu)
                        progress.write(json.dumps(sample) + '\n')
                        progress.flush()
                        if sample['returncode'] is not None:
                            break
                        try:
                            process.wait(timeout=poll_interval_seconds)
                        except subprocess.TimeoutExpired:
                            pass
        except BaseException as exc:
            failure = exc
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        record.update(status='PASS' if failure is None and process is not None
                      and process.returncode == 0 else 'FAIL',
                      returncode=None if process is None else process.returncode,
                      finished_utc=utc(), elapsed_s=time.monotonic() - start)
        if failure is not None:
            record['failure_reason'] = f'{type(failure).__name__}: {failure}'
        record_path.write_text(json.dumps(record, indent=2) + '\n')
    if failure is not None:
        raise failure
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return record


def gpu_serialized(function):
    """Use the shared GPU lease around a public GPU operation."""
    from functools import wraps
    @wraps(function)
    def wrapped(*args, **kwargs):
        with gpu_session():
            return function(*args, **kwargs)
    return wrapped


def training_health(directory):
    """Reject nonfinite native loss tables or upstream MACE JSON metrics."""
    import numpy as np
    from compact_mlff.evaluation.safety import complete_tail
    directory=Path(directory)
    native=directory/'loss.out'
    if native.exists():
        rows=[line for line in complete_tail(native) if line.strip() and not line.lstrip().startswith('#')]
        if rows:
            values=np.fromstring(rows[-1],sep=' ')
            if values.size==0 or not np.isfinite(values).all():
                raise RuntimeError('Nonfinite or malformed NEP training metrics')
    results=directory/'results'
    if results.is_dir():
        for path in results.glob('*train.txt'):
            rows=complete_tail(path)
            if not rows:continue
            data=json.loads(rows[-1])
            for key in ['loss','mae_e','rmse_e','mae_f','rmse_f']:
                if key in data and (data[key] is None or not np.isfinite(data[key])):
                    raise RuntimeError(f'Nonfinite MACE training metric: {key}')
