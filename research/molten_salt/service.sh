#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
gpu=$1; job=$2; file=$3; shift 3
[[ "$gpu" =~ ^[01]$ && "$job" =~ ^[a-z0-9-]+$ && "$file" =~ ^[a-z_]+\.py$ && -f "$here/$file" ]]
logs="$root/runs/molten_salt/logs"
mkdir -p "$logs"
py="$root/.venv/bin/python"
case "$file" in
    melt.py|salt_md.py|smoke.py|pressure.py|mixtures.py|qualify.py|coverage_salt.py|repeat_melt.py|solvent.py|blind_mixture.py|solvent_md.py|inspect_solvent.py)
        py="${MACE_PYTHON:-$root/.venv/bin/python}";;
esac
worker=(/usr/bin/env COMPACT_MLFF_ROOT="$root"
    PYTHONPATH="$here:$root/src:$root/runs/latent/lib:$root/research/latent_water${LAMMPS_PYTHON:+:$LAMMPS_PYTHON}"
    LD_LIBRARY_PATH="$root/runs/p51/lmp" CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1
    OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$logs/mpl" MACE_PYTHON="${MACE_PYTHON:-$root/.venv/bin/python}"
    "$py" -u "$here/$file" "$gpu" "$@")
if systemctl --user is-active --quiet default.target; then
    exec systemd-run --user --unit="salt-$job" --property=Type=exec --property=RemainAfterExit=yes \
      --property=StandardError=inherit --property=StandardOutput=append:"$logs/$job.log" \
      --working-directory="$here" "${worker[@]}"
fi
# A failed systemd user manager cannot supervise a new transient unit. Keep
# workers detached on a dedicated tmux socket with the same leases and logs.
exec tmux -L molten-salt new-session -d -s "salt-$job" -c "$here" \
    /bin/bash "$here/detached.sh" "$logs/$job" "${worker[@]}"
