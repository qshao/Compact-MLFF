# Matched CUDA replay and a physically guided mixture

This follow-up tests a 48,213-parameter water model against the [capacity sweep](CAPACITY.md). The speed target is an energy and force evaluation under 3 ms on 64 waters in FP64. The accuracy goals are 0.05 eV/Å component RMSE and 3 meV/atom energy RMSE. A separate goal is a threefold speed advantage over an optimized MACE model at comparable accuracy.

## Architecture

[HybridWater](hybrid.py) retains the width-85 shared representation, continuous bond-order and angular energy, centered charge and two dispersion channels of L. A learned linear map mixes the 32 radial and species bins before vector and traceless second-moment contractions. This adds 48 rotationally invariant correlations between distinct neighbor environments. The contractions use a smooth inverse hyperbolic sine transform to reduce sensitivity to large inputs.

Four learned scalar corrections act on local energy only. Each sees the 85 shared features, a charge signal and two dispersion signals. For the ordinary, distorted, coordination and close-contact [geometric priors](PHYSICAL_MOE.md) p, the routing weights are proportional to

```
(0.9 p + 0.025) exp(1.5 tanh(logits))
```

Zero initial logits give a softened physical prior. Every expert receives gradients in ordinary environments. The learned term can adjust the prior within a bounded range. Derivatives include the routing and the latent variables. No hard assignments or molecule lists enter the energy. The model changes multiple features at once, so a difference from L cannot be attributed to routing alone.

## Protocol

* Train from scratch with seeds 37123 and 37124, each using the existing 1,270 training frames, training-only energy gauge and 24-epoch schedule. Score all 158 validation frames, including those that fail the fixed-water assignment check. Only the training and validation files are opened.
* Use the same two LAMMPS starts per seed, 300 K velocity initialization, 0.25 fs timestep and 2,000 NVE steps. Report completion, temperatures and measured integration-loop throughput. Trajectory checks and setup outside the integration loop are excluded.
* Use the original 12 validation frames to inspect router weights and perturbations. Zero the learned logits to recover the softened prior, then independently zero each expert output without renormalization. This probes the trained network without refitting.
* For each repeat on GPU 0, benchmark both validation structures at indices 0 and 7. Use identical FP64 settings, device, cell, positions, CUDA stream protocol and software environment for MACE, cuEquivariance-converted MACE and the compact models. Each model keeps its own trained cutoff, graph and physics. The MACE checkpoint is the same in both implementations. For the compact models, use the same seed within each repeat. Both repeats used GPU 0 because GPU 1 was in use. The second repeat reversed the engine order. An interrupted earlier timing run on GPU 1 was excluded.
* Each measurement covers an on-device position copy and a single energy and force calculation using an already built neighbor list. Compilation, graph capture, graph construction, host transfers, integration and stress are excluded. The compact implementations use the native fixed-cell PME adjoint for both eager and replay timing. Earlier direct PyTorch timings used the reference PME path and a different runtime.
* Before measuring, compare MACE against archived energy and force predictions after undoing the known training gauge in the stored energies. Compare the compact path to direct PME. Move one atom by 0.0001 Å at fixed edges, verify the force changes, then compare replay outputs to eager outputs at the changed and restored positions. The tolerance is 1e-7 in eV and eV/Å. The benchmark checks device occupancy immediately before and after each timing block.
* Take five warmups, then five synchronized batches of 20 evaluations and report the mean of four medians (two geometries by two repeats). This is a small fixed-neighbor benchmark. It cannot predict end-to-end LAMMPS speed at larger system sizes.

## Reproduction

Use the [workstation setup](README.md), compiled native stencil, full response cache and archived local P6 weights. The training environment uses the project virtual environment. The timing launcher uses the separate local mlff-base environment for all engines. Change its interpreter path if needed. Run from this directory with fresh service names. The replay jobs wait for training completion. Workers pause on contention and can resume from saved checkpoints or completed benchmark rows.

```bash
WATER_GPU=0 bash launch.sh hybrid0 hybrid_fit.py
WATER_GPU=0 bash replay.sh matches0 matches0 37123 moe hybrid mace cueq l
# Wait for matches0 to finish before reusing GPU 0.
WATER_GPU=0 bash launch.sh repeat1 repeat_fit.py 37124
WATER_GPU=0 bash replay.sh secondmatch matches1 37124 l cueq mace hybrid moe
# After both benchmarks complete
"$P" hybrid_report.py
"$P" hybrid_plot.py
"$P" -m pytest -q test_*.py ../../tests/test_latent.py
```

The previous capacity experiment and small physical pilot pinned the earlier trainer. To reproduce those exact source hashes, use local revision 7369e24. Their existing evidence is preserved.

## Measured results

| Model | Force RMSE (eV/Å) | Energy RMSE (meV/atom) | Eager ms | Replay ms |
|---|---:|---:|---:|---:|
| MACE | 0.0547 | 6.11 | 54.37 | 11.48 |
| MACE with cuEquivariance | 0.0547 | 6.11 | 67.91 | 7.50 |
| Hybrid 48K | 0.0765 | 2.35 | 49.88 | 3.15 |
| Dense 25K | 0.1347 | 4.31 | 30.08 | 2.18 |
| MoE 10K | 0.1330 | 4.42 | 34.37 | 2.23 |

![Speed and force error distribution](evidence/hybrid/comparison.png)

The hybrid reduced average force RMSE by 42.5% relative to the 10K model. It met the energy target. Its fixed-graph replay was 2.38 times faster than converted MACE and 3.65 times faster than plain MACE. The force error remains about 40% higher than MACE. The 3 ms and threefold targets against the fastest measured reference remain open. The earlier 24× comparison mixed eager and replay execution.

MACE used 12,264 and 11,880 directed edges and the hybrid used 4,554 and 4,340. These times compare the actual models with their trained neighborhoods. The difference cannot be attributed to parameter count alone. Maximum deviations in the energy and force checks were below 8 × 10⁻¹³ in eV and eV/Å. The timing environment used PyTorch 2.11.0+cu126, MACE 0.3.16, cuEquivariance 0.10.0 and torch-pme 0.6.0. cuEquivariance parity was tested on the two timed frames. The MACE accuracy figures use the archived full validation predictions.

All four 2,000-step LAMMPS runs completed at 198–205 steps/s. Final temperatures were 534–614 K. This does not qualify a production potential. The mean force RMSE was 0.0485 on the 88 frames passing the fixed-water assignment check and 0.1012 on the remaining 70. We retain all frames in the primary score.

The ordinary expert received 96.5–96.9% of the mean routing weight on the 12 diagnostic frames. Muting each expert separately increased force RMSE for both seeds. Low weight alone is insufficient to infer a dormant expert. [Geometry and training diagnostics](DIAGNOSIS.md) examine transfer and error concentration.

[Timing and parity results](evidence/hybrid/timing.json) · [Seed 37123](evidence/hybrid/seed-37123.json) · [Seed 37124](evidence/hybrid/seed-37124.json)

Run `"$P" hybrid_report.py --saved` to recompute the comparison from the archived seed records. The exact control trainer hashes precede the [optional tail and geometry experiments](OBJECTIVES.md) and are available at local revision e725118.
