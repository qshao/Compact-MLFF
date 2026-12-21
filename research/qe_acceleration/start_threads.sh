#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
base="$root/runs/qe_acceleration/threads-001"
mkdir -p "$base"
exec systemd-run --user --unit=qe-p1-threads-gpu1 --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/worker.log" --working-directory="$root" \
 /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research" \
 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$base/mpl" "$root/.venv/bin/python" -u -m qe_acceleration.threads
