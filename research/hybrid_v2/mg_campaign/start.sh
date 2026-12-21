#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root=$PWD
base=$root/runs/hybrid_v2/mg-campaign-001
mkdir -p "$base"
task=$1
shift
py=$root/.venv/bin/python
python_path="$root/research/molten_salt:$root/src:$root/runs/latent/lib:$root/research"
libs=()
case "$task" in
    label|verify|nve) device=$1;;
    sample|relocate) device=$1; py="${MACE_PYTHON:?Set MACE_PYTHON}";;
    scale|gpucheck|precision|mixed|coarse|liquid_probe|resume_liquid|native_run|numerics|extended|mpa32|packing_check)
        device=$1
        if [ "$task" = packing_check ]; then device=""; fi
        py="${MACE_PYTHON:?Set MACE_PYTHON}"
        python_path="$python_path:$root/research/latent_water${LAMMPS_PYTHON:+:$LAMMPS_PYTHON}"
        libs=(LD_LIBRARY_PATH="$root/runs/p51/lmp")
        ;;
    chain|fit|design|evaluate|diagnose|prepare|checks|parity|convergence|paths|analysis) device="";;
    *) exit 2;;
esac
[[ "$device" =~ ^[01]?$ ]]
name="mgcamp-$task"
for arg in "$@"; do
    [[ "$arg" =~ ^[a-z0-9_-]+$ ]]
    name="$name-$arg"
done
remaining=$((1797889430-$(date +%s)))
test "$remaining" -gt 60
systemd-run --user --unit="$name" --property=Type=exec --property=RemainAfterExit=yes \
    --property=Restart=on-failure --property=RestartSec=60 --property=StartLimitIntervalSec=10800 \
    --property=StartLimitBurst=2 --property=RuntimeMaxSec="$remaining" --property=StandardError=inherit \
    --property=StandardOutput=append:"$base/$name.log" --working-directory="$root" \
    /usr/bin/env COMPACT_MLFF_ROOT="$root" PYTHONPATH="$python_path" "${libs[@]}" \
    CUDA_VISIBLE_DEVICES="$device" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLCONFIGDIR="$base/mpl-$name" /bin/bash -c '
        left=$((1797889430-$(date +%s)-10))
        if [ "$left" -gt 0 ]; then exec timeout --kill-after=5 "$left" "$@"; fi
    ' mgcamp "$py" -u -m "hybrid_v2.mg_campaign.$task" "$@"
