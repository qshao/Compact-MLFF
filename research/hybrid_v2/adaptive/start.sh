#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root=$PWD
base=$root/runs/hybrid_v2/adaptive-001
mkdir -p "$base"
case "$1" in oracle|cache|compare|screen|dynamics) task=$1;; *) exit 2;; esac
if [[ "$task" != oracle ]]; then base=$root/runs/hybrid_v2/adaptive-002; mkdir -p "$base"; fi
systemd-run --user --unit="adaptive-$task" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=30 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=2 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/$task.log" --working-directory="$root" \
 /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research" \
 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$root/.venv/bin/python" -u -m "hybrid_v2.adaptive.$task"
