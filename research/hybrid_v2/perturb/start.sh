#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root=$PWD
base=$root/runs/hybrid_v2/perturb-001
mkdir -p "$base"
task=$1
shift
case "$task" in label|bench|verify) device=$1;; fit|design|contacts) device="";; *) exit 2;; esac
name="perturb-$task${1:+-$1}"
systemd-run --user --unit="$name" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=45 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=2 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/$name.log" --working-directory="$root" \
 /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research" \
 CUDA_VISIBLE_DEVICES="$device" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$root/.venv/bin/python" -u -m "hybrid_v2.perturb.$task" "$@"
