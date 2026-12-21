#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root=$PWD
base=$root/runs/hybrid_v2/switched-001
mkdir -p "$base"
task=$1
shift
case "$task" in cache|score|verify|scan|md|diagnose|ordered|response|timestep|expand|sensitivity) ;; *) exit 2;; esac
name="switched-$task${1:+-$1}"
systemd-run --user --unit="$name" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=45 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=2 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/$name.log" --working-directory="$root" \
 /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research" \
 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$root/.venv/bin/python" -u -m "hybrid_v2.switched.$task" "$@"
