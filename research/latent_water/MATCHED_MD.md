# Full LAMMPS benchmark for the hybrid and MACE

## Measurement protocol

This is the end-to-end counterpart of the [fixed-neighbor comparison](RICH.md). The models are the original 24-epoch hybrid seed 37123 and one existing MACE checkpoint evaluated with standard and cuEquivariance kernels. Both MACE variants use identical weights. Their initial energy and force predictions are compared directly. The compact model and MACE have different accuracy, cutoffs and neighborhood sizes.

Each size uses one validation geometry (ch_water:1293) replicated along the cell vectors. The initial ASE data file, including positions and initial velocities drawn at 300 K with center-of-mass motion removed, must have identical SHA-256 for all three runs at that size. NVE is unthermostatted and the initial configurations are not equilibrated at 300 K. Different potentials may follow different trajectories. These are throughput and short energy-conservation checks on tiled liquid water.

* Each run uses one LAMMPS rank, one RTX A6000, FP64, CUDA graph replay, 0.25 fs integration and a fixed cell. All three models run on the same device per size. GPU 0 runs 64–512 waters. GPU 1 runs 1,024 waters. The two devices can operate independently.
* LAMMPS builds a full binned list at each model's trained cutoff plus a 0.5 Å skin. The callback maps ghost atoms to local indices and periodic shifts. Each model uses the same allocation policy of 15% extra edge capacity plus 128 entries. Padding uses a noninteracting periodic self image. Overflow aborts. Rebuilds update graph buffers in place.
* The shared Python fix external callback evaluates the current model at each integration step and sends energy and forces back to LAMMPS. This measures the supplied integration. Results may differ for native pair styles, other precision modes, different skins or GPU-resident integration.
* Direct energy, force and offset-adjusted LAMMPS potential energy checks must agree within 10⁻⁸ in eV or eV/Å at initialization, after warmup and after timing. The MACE check rebuilds a separate unpadded graph using its own calculator. The hybrid check uses reference PME. Numerical agreement verifies execution of the respective model, not physical accuracy.
* Wall time sums 20 synchronized blocks of 100 steps including Python callbacks, integration, host transfers, neighbor rebuilds and thermo output. Setup, graph capture, ten warmup steps and separate reference checks are excluded. Each timed interval covers 0.5 ps. Throughput in ns/day is 43.2 divided by elapsed seconds. Peak memory is the maximum allocated by PyTorch on the device during timing, excluding allocator reserves and external libraries.
* Drift is the fitted slope of total energy per atom in meV/atom/ps. Maximum deviation is the largest absolute change from the post-warmup total energy in meV/atom. Both use samples every 100 steps including the starting point. One short trajectory per model and size cannot establish long-term drift, stability or statistical uncertainty.

## Reproduction

The workstation launcher uses the environment from [the fixed-neighbor trials](HYBRID.md) with the LAMMPS Python module and shared library. Run from this directory with the compiled native stencil, the local trained checkpoints and normalized water dataset. Each service waits for an idle GPU and acquires a physical-device lease. Reuse the same size list with a new service name to recover. Completed cases are retained and an interrupted case restarts from identical initial conditions. Use a new output directory for a changed protocol.

```bash
WATER_GPU=1 bash matched_md.sh mdlarge 1024
WATER_GPU=0 bash matched_md.sh mdsmaller 64 128 256 512
# Once all five completion records exist
"$P" matched_report.py
```

The [driver](matched_md.py) stores logs, input data and per-case receipts under runs/matched-md. See [the archived results](evidence/matched_md/results.json) for the sampled energy and temperature changes, times, memory, rebuild counts, initial prediction comparison and endpoint checks. Historical source checks for the preceding study use revision f53f487, before the common callback accepted an optional engine factory.

## Results

All 15 cases completed the timed interval. At 1,024 waters the hybrid delivered 0.479 ns/day, 6.03× the throughput of MACE and 3.91× that of MACE with cuEquivariance. The hybrid used a 4.0 Å local cutoff and MACE used 5.5 Å. The [validation force RMSE](HYBRID.md) was higher for the hybrid (0.0765 versus 0.0547 eV/Å). These differences and the specific software integration limit generalization.

![Measured full step times and speed ratios](evidence/matched_md/throughput.png)

**Memory limitation.** Peak MiB is the live allocation counter after resetting statistics following capture and warmup. CUDA graph workspaces allocated during capture and retained for replay are not reliably reflected. Values also depend on process history. In particular the low 1,024-water MACE counters do not establish a lower memory requirement. Do not use this column for hardware sizing or ranking total GPU footprint.

| Waters | Model | Wall s | ms/step | ns/day | Peak MiB | Drift | Max deviation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | Hybrid | 9.69 | 4.845 | 4.4585 | 63 | +0.0773 | 0.1410 |
| 64 | MACE | 36.39 | 18.194 | 1.1872 | 71 | +0.0751 | 0.1485 |
| 64 | MACE + cuEq | 24.50 | 12.249 | 1.7633 | 53 | +0.0751 | 0.1485 |
| 128 | Hybrid | 14.52 | 7.258 | 2.9759 | 139 | +0.1147 | 0.1515 |
| 128 | MACE | 67.40 | 33.701 | 0.6409 | 123 | +0.1094 | 0.1647 |
| 128 | MACE + cuEq | 44.54 | 22.271 | 0.9699 | 105 | +0.1094 | 0.1647 |
| 256 | Hybrid | 24.26 | 12.128 | 1.7810 | 241 | +0.0730 | 0.1573 |
| 256 | MACE | 133.01 | 66.504 | 0.3248 | 178 | +0.0912 | 0.1725 |
| 256 | MACE + cuEq | 86.73 | 43.366 | 0.4981 | 161 | +0.0912 | 0.1725 |
| 512 | Hybrid | 44.49 | 22.245 | 0.9710 | 392 | +0.0909 | 0.1503 |
| 512 | MACE | 270.54 | 135.272 | 0.1597 | 238 | +0.0878 | 0.1537 |
| 512 | MACE + cuEq | 177.95 | 88.973 | 0.2428 | 220 | +0.0878 | 0.1537 |
| 1024 | Hybrid | 90.27 | 45.135 | 0.4786 | 450 | +0.0952 | 0.1399 |
| 1024 | MACE | 544.22 | 272.112 | 0.0794 | 105 | +0.0860 | 0.1424 |
| 1024 | MACE + cuEq | 352.59 | 176.297 | 0.1225 | 88 | +0.0860 | 0.1424 |

| Waters | Hybrid speedup over MACE | Over MACE + cuEq |
|---:|---:|---:|
| 64 | 3.76× | 2.53× |
| 128 | 4.64× | 3.07× |
| 256 | 5.48× | 3.58× |
| 512 | 6.08× | 4.00× |
| 1024 | 6.03× | 3.91× |
