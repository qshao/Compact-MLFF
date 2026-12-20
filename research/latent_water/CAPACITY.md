# Can a 10K water potential compete with MACE?

This development study tests whether adding parameters improves forces and whether learned routing uses those parameters effectively. All six models share the [continuous bond formulation](BONDING.md), periodic electrostatics and damped inverse-sixth-power dispersion. The force target is 0.05 eV/Å and the energy target is 3 meV/atom. A threefold inference speedup over MACE and stable dynamics are separate goals.

## Model design

| Model | Parameters | Width | Residual blocks | Dispersion channels |
|---|---:|---:|---:|---:|
| XS | 1,410 | 16 | Original angular control | 1 |
| S | 4,947 | 27 | 1 | 2 |
| M | 9,717 | 45 | 1 | 2 |
| MoE | 9,957 | 45 | 1 mixture of 4 experts | 2 |
| L | 24,957 | 85 | 1 | 2 |
| XL | 59,179 | 107 | 2 | 2 |

XS reproduces the earlier architecture. S through XL use species-resolved scalar, vector and traceless second-moment invariants, one radial message pass with eight channels, and a nonlinear network for environment-dependent Morse parameters. A single centered latent charge channel is retained. The learned dispersion channels use a common spatial kernel. A local edge cutoff of 4 Å applies to each message pass.

M and MoE have the same input representation, message width and output heads. The dense residual block has one hidden layer of 45 units. Each expert uses 11 hidden units. A softmax router reads the atomic embedding, a provisional charge signal and two provisional dispersion values from shared heads. It blends all four residual updates before final energy and latent prediction. Forces include derivatives of the routing weights. Smooth routing avoids discontinuities at ties and evaluates all experts. A low routing weight does not save computation.

S, M and L isolate width within the same architecture. XS and XL also differ in representation or depth. Differences between M and MoE reflect both gating and the partition of the hidden layer. No expert has a predefined chemical role.

## Protocol

* Two seeds (37123 and 37124), one per physical GPU. Each fit uses 24 epochs of 1,270 training frames and the same shuffled order within each seed. Adam, learning rate schedule, gradient clipping and loss weights follow [the original training study](TRAINING.md). All fits use energy and force labels only. The energy offset is fitted on training frames.
* All 158 validation frames are scored. The final split stays closed. The P6 MACE, MACE-LES, NEP and qNEP predictions are matched by ID and verified against their archived hashes. These references used different optimization budgets. Validation measures in-distribution development performance.
* Cached first derivatives are checked against direct particle mesh Ewald energies, forces and training gradients. Direct force RMSE and native CUDA graph parity are rechecked on validation indices 0 and 7. Inference timing uses the first validation geometry, 192 atoms, FP64, prebuilt neighbor lists, five warmups and five synchronized batches of 20 energy-and-force evaluations. We report the mean of the per-device medians. Eager MACE uses the verified P6 checkpoint. CUDA graph replay is an additional measurement for our models. These exclude neighbor construction, simulation integration and interprocess costs.
* For XS, M and MoE, each seed starts two LAMMPS NVE trajectories from validation indices 0 and 7. Each has 300 K velocity initialization and 2,000 steps of 0.25 fs. The [same water integrity monitor](BONDING.md) can stop trajectories. Completion alone cannot establish equilibrium.

## Do the neurons contribute?

The [diagnostic routine](capacity_audit.py) measures within-species standard deviation of each SiLU output across the first 12 validation boxes. It flags channels below 0.0001 for both species. A near-constant channel may encode species identity. We therefore also mask the lowest and highest variability groups in the first encoder layer, each approximately 10% of its width, and re-evaluate forces without refitting. Message and final residual block removal provide additional checks.

For MoE we report average routing weights, within-species means, top-choice frequency, and the exponential of mean per-atom routing entropy. The latter ranges from one for concentrated assignments to four for uniform mixtures. A uniform-gate control disables environmental routing. Four further controls remove one expert at a time and renormalize the remaining weights. A change in force predictions demonstrates influence, while a rise in error supports usefulness under this perturbation. These checks cannot establish a unique chemical interpretation.

## Reproduction

Use the workstation [setup](README.md) and the same normalized water data, D3 cache, trusted local P6 archives and CUDA extensions. The services wait for the final cache receipt and a free GPU. Jobs persist after the terminal closes and write logs under runs. Use fresh service names when restarting a stopped job. Existing protocol records must match, and completed fits and optimizer checkpoints are reused.

```bash
WATER_GPU=0 bash launch.sh fullcache full_cache.py
WATER_GPU=0 bash launch.sh capacity0 capacity_study.py
WATER_GPU=1 bash launch.sh capacity1 capacity_study.py
# After both workers finish
"$P" capacity_report.py
"$P" -m pytest -q test_*.py ../../tests/test_latent.py
```

The full response cache is local to this workstation. The final evidence contains the split identifiers, model hashes, training histories, timing replicates, force diagnostics and trajectory summaries.

## Error tolerance and rare failures

[Checkpoint error table](evidence/capacity/TAILS.md) · [Individual frame records](evidence/capacity/tails) · [Results by geometry](evidence/capacity/strata)

The force target of 0.05 eV/Å is an aggregate accuracy goal. We have no validated per-atom safety threshold. For a frame with N atoms, component RMSE is the square root of the sum of squared vector residuals divided by 3N. A single vector error of 1.2 eV/Å in a 192-atom box otherwise predicted exactly already gives 0.05 eV/Å. Averaging over additional frames dilutes that spike further.

* Use the pooled RMSE for an overall comparison and the frame P75 to describe the upper part of the common range.
* Track P95, P99, and the mean of the worst eight frames (rounded up from 5% of 158). P99 depends on only a few observations here. Publish the maximum along with the configuration ID and worst atom so the geometry and label can be audited.
* Keep the worst atom's vector norm separate from the frame RMSE. The records also include absolute energy errors in meV/atom and the distribution of per-frame peak vector errors.
* Investigate physically implausible errors individually. Do not discard a valid high-error geometry to improve the score. Before using a tolerance to reject simulations, calibrate it against independent trajectory failures, timestep, species and intended thermodynamic conditions. Reference errors require labels. A live simulation needs a calibrated proxy or an independent reference evaluation.

On all 158 validation frames MACE-LES improves over MACE in pooled force RMSE (0.0515 vs 0.0547 eV/Å) and P95 (0.0840 vs 0.0907), yet has a larger worst frame (0.2312 vs 0.1696). The worst-eight means are very close (0.1250 vs 0.1247). The 88 frames accepted by the existing water assignment check have smaller maxima (0.0473 and 0.0483). The other 70 are retained and reported separately. Failed molecular assignment does not invalidate a DFT label. Frame ch_water:0481 has a shortest O–O distance of 1.61 Å and a hydrogen whose nearest oxygen is 2.69 Å away. Both standard MD starts pass the assignment check.

[Earlier bonding runs](evidence/bonding/outcomes.json) show why a single initial force error cannot certify dynamics. The order model with seed 37124 stopped at step 1,500 from validation index 7, its lowest-error starting configuration among the 12 previously scored frames. The cause of that later assignment ambiguity is unknown. To diagnose causality, retain configurations leading up to a guard event and recalculate reference forces on them, with matched stable controls and a reduced-timestep rerun.

For persistent CPU reporting, run `bash finish_capacity.sh` after launching the workers. Alternatively, run `"$P" capacity_tails.py`, `"$P" capacity_scope.py`, `"$P" capacity_report.py` and `"$P" capacity_plot.py` after completion. The workstation GPU launcher checks for other compute processes and yields its capacity worker if another job appears. Restart uses the last completed checkpoint.

## Full sweep results

Each row is the mean of two seed-level results on the same 158 validation frames. Timing columns are milliseconds per prepared 192-atom frame. NVE counts use the two starts for each seed. The table records completion of the integrity checks.

| Model | Parameters | Energy RMSE (meV/atom) | Force RMSE (eV/Å) | Eager ms | Replay ms | NVE completed |
|---|---:|---:|---:|---:|---:|---:|
| xs | 1,410 | 7.120 | 0.17804 | 70.793 | 1.482 | 4/4 |
| s | 4,947 | 4.650 | 0.14328 | 82.106 | 1.972 | — |
| m | 9,717 | 4.440 | 0.13667 | 79.792 | 2.011 | 4/4 |
| moe | 9,957 | 4.416 | 0.13300 | 73.542 | 2.256 | 4/4 |
| l | 24,957 | 4.311 | 0.13467 | 75.481 | 2.100 | — |
| xl | 59,179 | 5.670 | 0.18247 | 79.887 | 2.319 | — |

The learned MoE had the lowest mean force error of our sweep, 2.7% below dense M. Its two RMSEs were 0.1302 and 0.1358 eV/Å. Archived NEP achieved 0.1323, qNEP 0.1116, MACE 0.0547 and MACE-LES 0.0515. L achieved our lowest energy error. No configuration met both accuracy targets. The XL force RMSE was 0.1333 for one seed and 0.2317 for the other. The latter included a 36.29 eV/Å atomic error at ch_water:0481 despite a P99 frame RMSE of 0.2894. The other XL seed had a maximum atomic error of 4.26.

![Capacity, learned gate weights and removal tests](evidence/capacity/capacity.png)

The 12-frame diagnostics flagged zero low-variation SiLU channels in M or MoE. Removing the four least variable of M's 45 encoder channels increased RMSE from 0.1398 to 0.1500 and from 0.1459 to 0.1618 across the two seeds. Removing the four most variable channels raised those errors to 0.4814 and 0.8200. XL had 27 low-variation channels out of 333 in the weaker seed and none in the other. These results cannot establish that a particular channel caused a failure. The [physically routed pilot](PHYSICAL_MOE.md) tests an alternative to the learned router's concentration on expert 3.

The MACE eager median averaged 54.21 ms across the two devices. Our MoE took 73.54 ms eager and 2.26 ms with optimized CUDA replay. The comparison lacks an equivalently optimized MACE measurement. We have not established a threefold speedup at matched accuracy. All 12 NVE trajectories completed, but final temperatures ranged from 495 to 616 K after 300 K initialization. No liquid equilibrium or long-term stability claim follows.

[Per-fit results and trajectories](evidence/capacity/outcomes.json) · [Protocols and timing references](evidence/capacity/protocols.json) · [Archived predictions summary](evidence/capacity/archives.json) · [Full tails](evidence/capacity/TAILS.md)
