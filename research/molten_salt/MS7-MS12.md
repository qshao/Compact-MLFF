# MS7–MS12 · Compact ionic models after the QE study

## Handoff and scope

Start after the [staged QE benchmark](../qe_acceleration/README.md) finishes successfully. The [MS7 service](../hybrid_v2/start_ms7.sh) waits for qe-staged-gpu1 to exit successfully, checks report counts and selection hashes, and runs a CPU diagnostic. Check `runs/hybrid_v2/ms7-001/worker.log` and complete.json. A completed benchmark with no winning settings still permits MS7. Review actual parity, throughput and storage per salt before using any changes for DFT. Default to the validated recipe when in doubt. An incomplete benchmark needs diagnosis.

The scheduled Codex continuation handles the remaining research and implementation. Read AGENTS.md and the governing specification. Continue from verified receipts, never duplicate a running task. Use separate durable user services and logs with checkpoint recovery for long jobs. Lease one idle GPU per job, prefer GPU 1 and leave unrelated jobs alone. Use training data only for selection and offsets. Never use sealed labels for tuning. Preserve all earlier results. Record code, inputs, seeds, split groups, costs, failures and decisions in stage reports and docs/IMPLEMENTATION_PROGRESS.md. A failed scientific gate calls for diagnosis and retesting with independent evidence before advancing the affected claim. No remote publication.

## MS7 · Find the causes of large errors

Start with the [whole-melt audit](../hybrid_v2/SELECTION_RESULTS.md) and the [256 labels per salt](../hybrid_v2/TRAIN256.md). Replay each excluded melt with both 372 and 702 coefficients using its original training-only regularization. The [first diagnostic](../hybrid_v2/ms7.py) checks historical scores and records component RMSE, energy, vector P75/P95/P99, maximum, counts above 0.8 eV/Å and the worst site's species, distances and coordination. Separate ordinary, compressed and outer-shell frames.

Then compare high-error sites against matched ordinary sites by melt, state, species, coordination, contact distance, local field and training coverage. Compare fixed-budget coverage substitutions, a smooth repulsive core, richer geometry and tail-weighted fits one factor at a time. Use all atoms for pooled quantiles. Track typical errors and tails separately. Test cutoff continuity, energy gradients and separating forces. Record persistent failures for MS8.

## MS8 · Iterative, physics-guided expansion

**First test label efficiency without new DFT.** Start with 32 or 64 known labels from each existing pool. Hold whole melts out for assessment. Hide remaining pool labels until acquisition. Keep parents, descendants and Mg response pairs grouped. Start methods from identical labeled sets and use at least three seeds. Compare random, uniform time, geometric diversity, uncertainty, D-optimal design and combined physics-guided selection. Compare at equal label counts and GPU-hours. Report spread across melts and sensitivity to seeds. This retrospective pool was already selected and cannot establish prospective performance.

1. Map atomic environments using species, pair distances, angles, coordination, density, local strain, fields and gradients, predicted dipoles, force magnitudes, latent features and Jacobians. Include descriptors independent of the fitted model.
2. Fit a small error predictor using only out-of-fold errors on acquired training data. Estimate expected vector error, probability above 0.1 and 0.3 eV/Å, frame extremes and Mg response error. Refit within each acquisition loop. Do not expose full-pool MS7 residuals to this benchmark.
3. Generate cheap candidates with classical or pretrained MLFF trajectories, temperature and density changes, local compression and expansion, angular and coordination changes, collective distortions and model-guided perturbations. Screen overlap, charge, duplicates and physical plausibility. Preserve difficult but meaningful structures as a separate stress stratum. For Mg, preserve the first 3.5 Å and perturb ions beyond 4 Å. Acquire both members together. No DFT during generation.
4. Normalize novelty, uncertainty, predicted error, information gain and physical relevance on the accessible pool. Fit weights inside training folds. Divide the weighted score by predicted DFT GPU time, counting both partners and failures. Reserve difficult environments and random exploration. Compare against an unweighted cost control.
5. For force Jacobian J and regularized information matrix A = λI + Σ JᵀJ, score log det(A + JᵀJ) − log det(A) using stable factorizations and consistent feature scaling. Compare with predicted variance reduction at difficult sites. Update A and nearest-site coverage after each pick. Limit redundancy within melts.
6. Before new labeling, require replicated improvements over random and existing selection on the chosen tail or response measure without unacceptable routine regressions. Freeze criteria before comparison. If gains fail to reproduce, revise the selector or representation first.

Illustrative allocation for the first 32 prospective labels per salt, counting each frame once.

| Primary purpose | NaCl | MgCl₂ |
|---|---:|---:|
| Natural liquid | 8 | 6 |
| High predicted error | 8 | 4 |
| Contact or coordination stress | 6 | 4 |
| Field response pairs, in labels | 4 | 12 |
| Parameter information | 4 | 4 |
| Random exploration | 2 | 2 |

Acquire eight labels per round from 256 to 288. Refit and rescore after every batch. Continue up to 320 only with evidence of gains. Predeclare stopping rules on training-only development folds. Track energy, force RMSE, P75/P95/P99, maxima, response, short-contact behavior, MD stability and improvement per GPU-hour. If improvement stalls, diagnose representation before buying more labels. Verify every accepted QE result against XML. Keep failed jobs in cost accounting.

## MS9 · Independent qualification

Freeze models, state points, seeds, sample times, stress paths and analysis before opening fresh labels. Sample independent melts uniformly at every tested state. Include routine and stress reports with all failures. Retain [MS2 engineering gates](MS2_PROTOCOL.md). Additional aspirational limits are force RMSE 0.05, vector P95 0.15 and maximum 0.50 eV/Å, energy RMSE 5 meV/atom. Never reuse qualification labels for revision. A revised model requires new confirmation.

## MS10 · Polarization

Compare nonpolarizable baselines, independent dipoles, one to three iterations, improved initialization and converged solves. Evaluate Mg coordination and paired central-force changes. Apply the [transfer protocol](TRANSFER_PROTOCOL.md) including at least 10% better independent response than the stronger nonpolarizable control, at most twice its step cost, absolute accuracy and stable dynamics. Use new independent evidence for changes after MS9.

## MS11 · LAMMPS deployment

Check single-GPU LAMMPS parity, neighbor lists, cutoff crossings, precision and energy conservation before timing. Compare FP64, FP32 and mixed precision against matched reference forces. Run 2,000 steps per size at 64, 128, 256, 512 and 1,024 formula units per salt. Record atom counts, matched MACE-MPA-0 comparisons, complete step time, throughput, memory, failures and drift. Apply the MS2 stability limits. Short trajectories establish screening evidence only.

## MS12 · Properties and transfer

For qualified systems evaluate partial radial distributions, coordination, diffusion and conductivity with independent replicas, finite-size checks and sampling uncertainty. Revisit LiCl–KCl endpoints and composition transfer, choline chloride–urea and molecular ionic liquids under the [original roadmap](MS1-MS6.md). Require liquid, connectivity, reference convergence and split checks for each chemistry. Distinguish interpolation, unseen combinations and retraining. Package reproducible inputs, tests, decisions and limitations locally.

### Local fallback for the first MS8 comparison

The [CPU replay](../hybrid_v2/ms8_replay.py) is queued via [start_ms8.sh](../hybrid_v2/start_ms8.sh) after the MS7 diagnostic receipt. Check ms8-replay and `runs/hybrid_v2/ms8-replay-001` before starting related work. The first scheduled continuation lacked the workstation mount. It was resumed, but verify access before relying on later unattended steps.

The pilot uses the consistently timed expansion only (210 NaCl and 240 MgCl₂ frames). Three blocks of whole melts are assessed separately with three initial seeds each. All six methods share initial labels and acquire 32 through 64 in increments of eight. Preserve Mg pairs. Fit the original 702 coefficients with fixed normalized ridge 0.0001. The time baseline fills largest gaps per melt. Geometry uses nearest species distances. Uncertainty uses grouped committee spread. Design uses a fixed 32-dimensional random projection of the force Jacobian for approximate log determinant gain. The combined pilot adds ranks for geometry, spread, projected gain and nearest-neighbor predictions of cross-fitted maximum error. Within each batch, update geometry and design after each selection. No external labels are acquired.

These are preliminary equal-count comparisons. Complete MS7 ablations, prospective cost modeling, physical field descriptors and replicated evaluation against the original selector before deciding on expansion. The service does not authorize new DFT or model promotion.

## MS7.5 and MS8 revision · December 21

See the [automated comparison](../hybrid_v2/MS75_MS8.md). Preserve the existing controls. Both new models passed short NVE screens but NaCl still has large block-held errors and MgCl₂ needs a converged electrostatic mesh before deployment. Each salt has eight unlabeled training candidates. Do not treat these as independent confirmation. Further labeling should compare targeted versus ordinary additions at equal cost and keep Mg pairs together. Continue to enforce contact constraints on every fit.

## MS8 prospective pilot · December 21

The [prospective comparison](../hybrid_v2/MS8_PROSPECTIVE.md) tests the revised candidate batch at equal **label count**. Actual GPU costs can differ. Record those costs separately and report the improvement per clean GPU-hour. The geometry comparison does not validate a general acquisition policy or authorize the larger illustrative allocation. The [runbook](../hybrid_v2/ms8/README.md) describes the persistent workers and evidence.
