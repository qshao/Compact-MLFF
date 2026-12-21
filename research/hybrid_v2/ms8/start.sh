#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root=$PWD
base="$root/runs/hybrid_v2/ms8-prospective-001"
mkdir -p "$base/logs"
task=$1
case "$task" in sample|label|evaluate) ;; *) exit 2;; esac
for gpu in 0 1; do
 py="$root/.venv/bin/python"
 device=$gpu
 if [[ $task == sample ]]; then py="${MACE_PYTHON:?Set MACE_PYTHON}"; fi
 if [[ $task == evaluate ]]; then device=""; fi
 systemd-run --user --unit="ms8-$task-$gpu" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/logs/$task-$gpu.log" --working-directory="$root" \
 /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research" \
 CUDA_VISIBLE_DEVICES="$device" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$base/logs/mpl-$task-$gpu" "$py" -u -m "hybrid_v2.ms8.$task" "$gpu"
done
