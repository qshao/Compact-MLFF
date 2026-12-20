#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
job=$1
shift
mkdir -p "$here/runs"
systemd-run --user --unit="water-$job" --property=Type=exec --property=StandardError=inherit \
 --property=StandardOutput=append:"$here/runs/$job.log" --working-directory="$here" \
 --setenv=WATER_AFTER="${WATER_AFTER:-}" --setenv=COMPACT_MLFF_ROOT="$root" --setenv=PYTHONPATH="$root/runs/latent/lib:$root/src${LAMMPS_PYTHONPATH:+:$LAMMPS_PYTHONPATH}" \
 --setenv=LD_LIBRARY_PATH="${LAMMPS_LIBDIR:-$root/runs/p51/lmp}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" --setenv=CUDA_VISIBLE_DEVICES="${WATER_GPU:-1}" \
 --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MPLCONFIGDIR="$here/runs/mpl" \
 "${MACE_PYTHON:-$root/.venv/bin/python}" -u "$here/wait_idle.py" replay_bench.py "$@"
