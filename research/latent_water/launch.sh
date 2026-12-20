#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
job=$1
gpu=${WATER_GPU:-0}
if [[ "$gpu" != 0 && ( "$gpu" != 1 || "$2" != "trajectory_study.py" && "$2" != "bond_fit.py" && "$2" != "bond_eval.py" && "$2" != "capacity_study.py" && "$2" != "hybrid_fit.py" && "$2" != "rich_fit.py" && "$2" != "rich_scale.py" && "$2" != "repeat_fit.py" && "$2" != "replay_bench.py" ) ]]; then exit 2; fi
shift
mkdir -p "$here/runs"
systemd-run --user --unit="water-$job" --property=Type=exec --property=RemainAfterExit=yes --property=StandardError=inherit --property=StandardOutput=append:"$here/runs/$job.log" --working-directory="$here" --setenv=COMPACT_MLFF_ROOT="$root" --setenv=PYTHONPATH="$root/runs/latent/lib:$root/src${LAMMPS_PYTHONPATH:+:$LAMMPS_PYTHONPATH}" --setenv=LD_LIBRARY_PATH="${LAMMPS_LIBDIR:-$root/runs/p51/lmp}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" --setenv=CUDA_VISIBLE_DEVICES="$gpu" --setenv=WATER_AFTER="${WATER_AFTER:-}" --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 "$root/.venv/bin/python" -u "$here/wait_idle.py" "$@"
