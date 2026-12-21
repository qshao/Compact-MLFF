# NaCl and MgCl₂ training expansion

The target is 256 labeled configurations per system. This is a new training campaign. Preserve the historical MS1–MS4 data and all validation and confirmation splits.

| System | Reused training labels | New melts | Selection per melt | Additional QE jobs |
|---|---:|---:|---|---:|
| NaCl | 40 original + 6 training compressions | 15, seeds 7601–7615 | 14 | 210 |
| MgCl₂ | 8 original pairs | 12, seeds 9201–9212 | 10 parents plus 10 outer-shell perturbations | 240 |

Use pretrained MACE-MPA-0 at fixed volume with independent velocity seeds. NaCl cycles the three previous temperature and density settings. MgCl₂ maintains 1150 K at the original packing density. Each 20 ps run checkpoints every 500 steps. Apply the respective original liquid screens before planning. Use the last 10 ps in equal time strata with a ±100 fs candidate window about each stratum center, two temporal anchors and greedy local-environment novelty selection. This guarantees at least 500 fs separation within each melt. Keep both members of each Mg pair together. Do not relax snapshots before labeling.

Use the previous converged single-GPU QE 7.6 PBE recipes and independently check SCF convergence, energy and forces against XML. Successful results have immutable input identities, audit records and receipt hashes. Each GPU takes alternating parent indices from each melt and holds its own exclusive device lease. The 48-hour launch window is a safety cap. Logs and checkpoints live under runs/hybrid_v2/train256. Use the following commands from the framework root to inspect the services and audited counts.

```bash
systemctl --user status hybrid256-{sample,label}-{0,1} --no-pager
base=runs/hybrid_v2/train256
tail -n 5 "$base"/logs/*.log
find "$base/ready" -name '*.json' | wc -l
for salt in nacl mgcl2; do find "$base/done" -name "$salt-*.json" | wc -l; done
```

The two label workers wait for GPU leases behind the samplers. A failed unit retries with a 90-second delay and a three-start hourly limit. After inspecting logs and addressing a failure, restart the affected user unit. Interrupted SCFs restart in fresh scratch. Transient user services survive session closure with lingering enabled. After a host reboot, within the original window, relaunch missing units using `bash research/hybrid_v2/train256.sh GPU TASK` for GPU 0 and 1 and tasks sample then label. Never bypass a failed liquid or reference check.

Completion requires both manifests in runs/hybrid_v2/train256/datasets/{nacl,mgcl2}/ plus successful round-trip verification. Exports train-{32,64,128,256}.extxyz are nested prefixes with historical labels first and new melts interleaved by parent. They support a preliminary learning curve. Size, coverage and number of melts change together. A controlled coverage experiment needs additional matched subsets and an independent evaluation. No claim that 256 suffices follows from completing the dataset.
