# Can a compact water model distinguish difficult local environments?

This study extends the [physical mixture](HYBRID.md) with angular order, chemical context and training-set prioritization. The experiments use neutral periodic water and a 4 Å local cutoff with latent electrostatics and dispersion via PME. The measurements use development data. No new electronic-structure calculations or final holdout labels enter the study.

## What changed

1. **Angular resolution.** For each central atom and neighbor species, [AngularPowers](rich_water.py) pools symmetric Cartesian tensors of the unit bond directions, weighted by the existing radial taper. Squared norms of order l give the double sum of weighted direction cosines raised to l, including self pairs. Linear combinations yield Legendre powers P3 and P4. There are 35 distinct Cartesian components through order four and four output scalars per atom. The calculation visits each edge once per fixed feature, without materializing pairs of neighbors. Angular order here describes resolution in angle. It does not imply an explicit four-body term.
2. **Chemical context.** Nine additional local signals encode deviation from expected coordination, smooth O–H bond weight with saturation at both ends, weighted extension, neighboring coordination, transition-region weight, longer O–H contacts, two local latent-charge contrasts and close H–H contacts. This branch estimates chemical environment from positions and species. Its learned charge proxy has no population labels, and its soft bond weights do not establish reactive accuracy. The combined 13 features pass through asinh and a bias-free projection into 85 hidden channels. Zero initialization reproduces the original energy and forces. The network recomputes its electrostatic and dispersion heads after the update.
3. **Representation-aware replay.** [The sampler](representation.py) keeps the three largest atomic force-vector errors per training frame. Among those centers it finds the nearest original 85-channel embedding of the same species from another frame. Let E, D and C be fractional ranks of vector error, latent distance and distance in the 13 new features. The latter features are scaled by species standard deviations floored at 0.01. A frame receives the mean of E × (D + (1 − D) × C) over its three centers. This favors both isolated environments and nearby embeddings with different chemistry or angles. It is a proxy for ambiguity in a restricted candidate pool. It cannot establish that the original network maps two distinct geometries identically. The blocked distance search is quadratic in the number of selected training centers and is never run during MD.

## Matched comparison

Each arm starts from the same 24-epoch checkpoint within a seed, with fresh Adam state, four further epochs, 1,270 updates per epoch and the same energy and force loss. The learning rate starts at 0.00024 and drops to 30% in epoch four. The control, angular and combined models see the same permutations. The targeted arm uses the combined architecture and replaces 158 bottom-half examples with 158 extra top-quartile visits in each of the two middle epochs. It sees every training example in the first and last epochs. Energy offsets are fitted on training alone. The 158 validation frames are used for evaluation only. These comparisons are conditional on warm starts and a short continuation budget.

## Large systems

[The scaling driver](rich_scale.py) tiles validation geometry 0 into 64, 128, 256, 512 and 1,024 water boxes. Each pair uses the same initial positions, Maxwell velocities at 300 K with center-of-mass motion removed, seed 37123 and 0.25 fs NVE steps. Each run uses one LAMMPS rank with full binned neighbors, a 0.5 Å skin, FP64 CUDA graphs and native mesh assignment. Initialization uses a short-range search to check unique water topology instead of storing all pair distances. No topology is imposed on the network. At fixed density and cutoff, local feature work scales with edge count. The mesh FFT has separate grid-dependent cost.

The timer covers 20 blocks of 100 steps after 10 warmup steps, including callback transfers, integration and rebuilds. Setup and independent direct PME checks are excluded. Timing order alternates by box size. The combined model uses [a CUDA moment kernel](powers.cu) with analytic first derivatives. Training uses regular PyTorch for higher derivatives. A separate fixed-coordinate replay comparison uses the same final padded graph and weights for both implementations. Its median of three 25-step batches excludes MD and rebuilds. A tiled geometry is a throughput test, not a sample of independent equilibrated larger systems. A short NVE run cannot qualify production stability.

## Reproduction

Use the [workstation environment](README.md) with LAMMPS Python bindings and shared library, torch-pme 0.6.0 and CUDA. Build on the target device architecture. The supplied build targets SM 86. Preserve the hybrid seed checkpoints, their evidence and the response cache from the [hybrid experiments](HYBRID.md). The original control scripts are archived in revision dfafd58. The new training entry point records source hashes, rejects mismatched baselines and checkpoints each epoch. Interrupted timing jobs resume at the last completed model and size. Use unique service names when relaunching.

```bash
bash build.sh
"$P" -m pytest -q test_*.py "$ROOT/tests/test_latent.py"
WATER_GPU=1 bash launch.sh rich123 rich_fit.py 37123
WATER_GPU=0 bash launch.sh rich124 rich_fit.py 37124
WATER_GPU=1 WATER_AFTER=rich-37123 bash launch.sh richscale rich_scale.py
# Once both seeds and scaling have completion receipts
"$P" rich_report.py
```

Read logs in runs/rich123.log, runs/rich124.log and runs/richscale.log. To use an experimental checkpoint, call rich_water.restore with its path and device. The returned calculator uses the stored energy offset. For accelerated fixed-cell inference, replace the combined model's powers module with NativePowers().cuda().eval() before constructing the Engine. Use the ordinary PyTorch model for training, stress and second derivatives.

## LAMMPS throughput

Mean milliseconds per timed step across 2,000 steps for each model and size. The last two columns measure only combined-model replay on the same frozen graph, with and without the new moment kernel. Both use the native PME stencil.

| Waters | Hybrid MD | Combined MD | Combined replay, PyTorch moments | Combined replay, CUDA moments |
|---:|---:|---:|---:|---:|
| 64 | 4.727 | 5.881 | 5.531 | 5.402 |
| 128 | 7.065 | 8.699 | 8.053 | 7.861 |
| 256 | 11.890 | 14.226 | 13.200 | 12.844 |
| 512 | 21.792 | 26.201 | 23.951 | 23.095 |
| 1,024 | 46.167 | 54.511 | 50.361 | 48.381 |

All ten runs completed. The new kernel reduced combined replay time by 3.9% on the largest box. Full combined MD still took 18.1% longer than the hybrid. The two models rebuilt neighbors 199 and 201 times respectively over the largest timed segment. CUDA angular values and both input derivatives agreed with PyTorch to within 2 × 10⁻¹³ in a random probe. Initial and final energy and force comparisons passed the 10⁻⁸ tolerance. These are numerical checks against their respective reference implementations. They do not measure accuracy against new quantum calculations. [Timing batches, energy changes, rebuilds and checks](evidence/rich/scaling.json)

## Validation results

Means over two seeds. Energy is RMSE in meV/atom. The remaining columns use eV/Å. RMSE uses force components. Percentiles and maxima summarize vector errors across 30,336 atoms within each seed before averaging.

| Arm | Parameters | Energy | RMSE | P75 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid control | 48,213 | 2.266 | 0.074778 | 0.10754 | 0.22017 | 0.45465 | 2.665 |
| Angular | 48,553 | 2.270 | 0.074697 | 0.10744 | 0.21949 | 0.45195 | 2.646 |
| Angular + chemistry | 49,318 | 2.273 | 0.074713 | 0.10746 | 0.21939 | 0.45372 | 2.695 |
| Combined + replay | 49,318 | 2.262 | 0.074604 | 0.10759 | 0.22000 | 0.44986 | 2.609 |

![Two-seed validation changes and measured step times](evidence/rich/comparison.png)

The targeted variant improved component RMSE by 0.23% and the mean maximum by 2.1% relative to the control. P75 rose slightly. Differences in the maximum between seeds exceeded the effect of the intervention. Retain the hybrid as the speed baseline. These short continuations do not determine whether adding diverse labels would help. See the [training record](DATA_PREPARATION.md), [seed 37123](evidence/rich/seed-37123.json) and [seed 37124](evidence/rich/seed-37124.json).

## Matched 1,024-water MACE comparison

Two validation boxes (0 and 7) tiled 4 × 2 × 2, FP64 on one RTX A6000, PyTorch 2.11.0+cu126. Each value averages two medians, each from five synchronized batches of 20 evaluations. The original hybrid seed 37123 is the 24-epoch checkpoint used in the [64-water comparison](HYBRID.md). MACE 0.3.16 and its cuEquivariance conversion share weights. Each model uses its trained neighborhood. Output checks include displaced and restored coordinates and direct hybrid PME or replicated MACE archive predictions.

| Model | Directed edges across the two boxes | Eager ms | CUDA replay ms | Hybrid speedup in replay |
|---|---|---:|---:|---:|
| Hybrid | 72,864 / 69,440 | 51.84 | 16.35 | 1.00× |
| MACE | 196,224 / 190,080 | 180.86 | 182.39 | 11.16× |
| MACE with cuEquivariance | 196,224 / 190,080 | 120.68 | 119.96 | 7.34× |

These timings cover energy and forces at fixed neighbors. The LAMMPS trials used continued checkpoints, a different software environment, padded skin lists, callbacks, rebuilds and integration. See the subsequent [matched full MD study](MATCHED_MD.md) for a separate end-to-end measurement. The original hybrid had 0.0765 eV/Å validation force RMSE versus 0.0547 for MACE. The speed comparison is specific to these checkpoints and includes differences in neighborhood size. [Raw timing batches and parity checks](evidence/rich/large.json)

```bash
WATER_GPU=1 WATER_AFTER=rich-scale bash replay.sh largecompare largecompare 37123 --1024 hybrid mace cueq
# After all six timing records exist
"$P" large_report.py
"$P" rich_plot.py
```
