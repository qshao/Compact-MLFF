#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
for salt in nacl-quarter; do
 base="$root/runs/hybrid_v2/ms8-refine-001/$salt"
 mkdir -p "$base"
 systemd-run --user --unit="ms8-refine-$salt" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/worker.log" --working-directory="$root" \
 /usr/bin/env PYTHONPATH="$root/src:$root/research:$root/research/molten_salt:$root/runs/latent/lib" \
 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$base/mpl" "$root/.venv/bin/python" -u -m hybrid_v2.revised_replay
done
