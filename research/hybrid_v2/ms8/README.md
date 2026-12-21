# MS8 workstation runbook

The [protocol](../MS8_PROSPECTIVE.md) fixes the comparisons and decision thresholds. This run depends on the local 256-frame archives, original MACE trajectories and model, QE GPU installation and verified PAW files. Use the original workstation checkout. Run the following from its root.

```bash
python3 research/hybrid_v2/ms8/status.py
systemctl --user list-units 'ms8-*' --all
tail -n 5 runs/hybrid_v2/ms8-prospective-001/logs/*.log
```

The status command reads only manifests and completion receipts. It estimates remaining QE time from successful calls for each salt, assuming both GPUs stay available. It counts a calculation in progress as a full job. GPU use can shift between salts as workers claim the next available frame.

## Execution and recovery

For the original campaign, the training plan was generated once with the following environment. Preserve the original code, inputs and records for restarts.

```bash
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
export COMPACT_MLFF_ROOT="$PWD"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m hybrid_v2.ms8.plan training
bash research/hybrid_v2/ms8/start.sh sample
bash research/hybrid_v2/ms8/start.sh label
bash research/hybrid_v2/ms8/start.sh evaluate
bash research/hybrid_v2/ms8/collect.sh
```

Run those launch commands only for absent units. Each stage launcher submits two units. For an existing failed unit, inspect its log and correct the cause before restarting just that unit with `systemctl --user restart UNIT`. Never bypass failed geometry or convergence checks. A lease limits each GPU to one intensive task. The services survive a closed terminal with user lingering enabled. Transient units must be submitted again after a reboot. Completed calculations resume from receipts. Interrupted single points can incur another attempt. Retry timings are excluded from gain comparisons.

## Evidence

Under `runs/hybrid_v2/ms8-prospective-001/`, the four manifests and their hashes in `frozen/` define 56 geometries. The six liquid checks are in `screen/`. QE logs, XML and warning records remain under `qe/`. The first NaCl job emitted IEEE warnings also observed during QE qualification. Its energy and force components agreed with XML within the 10⁻⁶ tolerances. The XML comparison checks consistency within the same calculation.

Each CPU worker writes six models and a `fits/<salt>/freeze.json` receipt before loading that salt’s evaluation labels. The collector checks fit counts, contact floors and file digests, then writes `REPORT.md` and `summary.json` after both salt reports exist. Inspect per-start results and the training and evaluation time separately. A pilot pass does not establish transferability, long-time stability or production readiness.
