#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
gpu=$1
task=$2
[[ "$gpu" =~ ^[01]$ && "$task" =~ ^(sample|label)$ ]]
base="$root/runs/hybrid_v2/train256"
mkdir -p "$base/logs"
py="$root/.venv/bin/python"
if [[ $task == sample ]]; then py="${MACE_PYTHON:?Set MACE_PYTHON}"; fi
exec systemd-run --user --unit="hybrid256-$task-$gpu" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/logs/$task-$gpu.log" \
 --working-directory="$root" /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research" \
 CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$base/logs/mpl-$gpu" "$py" -u -m "hybrid_v2.${task}256" "$gpu"
