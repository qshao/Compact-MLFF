#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mkdir -p "$here/runs"
systemd-run --user --unit="water-physical-pilot" --property=Type=exec --property=Nice=10 \
    --property=StandardError=inherit --property=StandardOutput=append:"$here/runs/physical-pilot.log" \
    --working-directory="$here" --setenv=PYTHONPATH="$root/runs/latent/lib:$root/src${LAMMPS_PYTHONPATH:+:$LAMMPS_PYTHONPATH}" \
    --setenv=LD_LIBRARY_PATH="${LAMMPS_LIBDIR:-$root/runs/p51/lmp}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" --setenv=CUDA_VISIBLE_DEVICES="" \
    --setenv=MPLCONFIGDIR="$here/runs/mpl" --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    "$root/.venv/bin/python" -u "$here/physical_pilot.py"
