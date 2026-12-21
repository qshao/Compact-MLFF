#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
case "$1" in
 auto_physics|auto_search|auto_guard|auto_candidates|auto_control|auto_dynamics|auto_acquire) ;;
 *) exit 2 ;;
esac
for salt in nacl mgcl2; do
 base="$root/runs/hybrid_v2/auto-001/$salt"
 mkdir -p "$base"
 systemd-run --user --unit="salt-$1-$salt" --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/$1.log" --working-directory="$root" \
 /usr/bin/env PYTHONPATH="$root/src:$root/research:$root/research/molten_salt:$root/runs/latent/lib" \
 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$base/mpl" "$root/.venv/bin/python" -u -m "hybrid_v2.$1" "$salt"
done
