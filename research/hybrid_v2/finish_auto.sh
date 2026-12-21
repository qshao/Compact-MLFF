#!/bin/bash
# Recheck all outputs after both matched MD controls finish.
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
base="$root/runs/hybrid_v2/auto-001"
if [[ ${1:-} != --collect ]]; then
  exec systemd-run --user --unit=salt-auto-collect --property=Type=exec --property=RemainAfterExit=yes \
    --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
    --property=StandardError=inherit --property=StandardOutput=append:"$base/collect.log" --working-directory="$root" \
    /bin/bash "$root/research/hybrid_v2/finish_auto.sh" --collect
fi
export PYTHONPATH="$root/src:$root/research:$root/research/molten_salt:$root/runs/latent/lib"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for salt in nacl mgcl2; do
  echo "Checking $salt trajectories"
  while [[ ! -f "$base/$salt/screen/previous.json" ]]; do
    systemctl --user is-active --quiet "salt-auto_dynamics-$salt" || exit 1
    sleep 60
  done
done
"$root/.venv/bin/python" -m hybrid_v2.auto_report
"$root/.venv/bin/python" -m hybrid_v2.auto_export
echo "Verified and exported both matched comparisons"
