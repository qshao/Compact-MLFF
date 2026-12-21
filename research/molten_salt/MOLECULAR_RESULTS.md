# Dry molecular liquids · initial studies

## MS5 · reline

**Decision.** Neither model passed the independent-packing accuracy gate. Keep the two molecular trajectories and the eight converged single points as research data. Do not use either candidate to run production simulations. All diagnostics refer to dry 1:2 choline chloride–urea at a trial density of 1.20 g/cm³ and a thermostat setting of 350 K. The 152-atom cell contains four choline ions, four chlorides and eight urea molecules. The intended domain excludes proton transfer and hydration.

Frozen MACE-MPA-0 proposed two 20 ps trajectories from separately packed starting geometries with different conformer and velocity seeds. Neither trajectory triggered a connectivity rejection. The [first](evidence/reline-9401.json) and [second](evidence/reline-9501.json) trajectories differed in donor contacts. Over the final 10 ps, the average counts of intermolecular hydrogen bonds per cell were 22.09 and 25.15. Chloride accepted 12.45 and 9.23 respectively. The median duration of a complete continuous episode was 50 fs in both, sampled every 25 fs. This excludes episodes that crossed a window boundary. Contact definitions, cation dihedrals, urea C–O orientation distributions and censoring counts appear in the [protocol](TRANSFER_PROTOCOL.md) and [diagnostics](evidence/ms5-decision.json). The difference between starts warrants longer equilibration and additional packings. No transport or density claim follows.

The periodic PBE PAW [convergence study](evidence/reline-convergence.json) supported 60/480 Ry at Γ under the screening criteria. Six labeled frames from the first packing supplied the training set. Two fixed-time frames from the second packing supplied the development test. Both fits used identical fixed electrostatics, with formal fragment charges spread evenly among heavy atoms. The model has no molecular charge response.

| Model | Energy RMSE, meV/atom | Component force RMSE | Atomic P95 | Atomic max | H-bond atom RMSE | Counterion-contact atom RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Local + PME | 9.68 | 0.555 | 1.476 | 6.241 | 0.788 | 0.880 |
| Local + PME + bonds and angles | 10.93 | 0.464 | 0.880 | 6.118 | 0.726 | 0.853 |

All force metrics use eV/Å. The [full validation record](evidence/ms5-validation.json) includes element-wise tails. Explicit molecular terms improved typical force errors, but energy error increased and extreme errors remained. Independent direct evaluation of the fit with explicit molecular terms reproduced the worst force error on a chloride with a 1.98 Å nearest H contact. Investigate chloride coordination coverage, the charge model and reference-method sensitivity before proposing a revised fit. Two validation frames cannot separate these explanations.

## MS6 · molecular sampling

All three development ion combinations completed 40,000 steps per independent packing and passed the initial structural screens. Sampled trials use 400 K. Two preliminary EMIM–TFSI starts failed on intermolecular C–N approaches in relaxation. [CPU replay 8406](evidence/tfsi-8406.json) and [CPU replay 8506](evidence/tfsi-8506.json) reproduced the two contacts at 1.641 and 1.643 Å. Rigid fragment translation and rotation increased minimum heavy-atom clearance on the second start from 1.970 to 2.780 Å without changing intramolecular distances. The accepted repacked trajectory retained the same contact criteria.

| System | Atoms | Training trajectory | Development trajectory |
|---|---:|---|---|
| EMIM–BF₄ | 192 | [9402](evidence/emim-bf4-9402.json) | [9502](evidence/emim-bf4-9502.json) |
| EMIM–TFSI | 204 | [9403](evidence/emim-tfsi-9403.json) | [9503](evidence/emim-tfsi-9503.json) |
| BMIM–BF₄ | 240 | [9404](evidence/bmim-bf4-9404.json) | [9504](evidence/bmim-bf4-9504.json) |

Sampling success alone does not establish chemical transfer, viscosity, conductivity, self-diffusion or production stability. A joint fit and a separate withheld-pair test are required for the transfer question.

### Separate and joint fits

All three development pairings passed their own cutoff and mesh tests. The [development bundle](evidence/ms6/manifest.json) preserves separate and joint coefficients, trajectory metadata and data partitions. Each pairing contributes six training frames and two validation frames from a second packing.

| Combination | Separate force RMSE | Joint force RMSE | Joint P95 | Joint max | Joint energy RMSE |
|---|---:|---:|---:|---:|---:|
| EMIM–BF₄ | 0.246 | 0.248 | 0.824 | 1.520 | 4.24 |
| EMIM–TFSI | 0.310 | 0.312 | 1.060 | 1.921 | 12.33 |
| BMIM–BF₄ | 0.250 | 0.247 | 0.841 | 1.575 | 3.45 |

Forces use eV/Å. Energy uses meV/atom. The [full errors](evidence/ms6/validation.json) and [direct worst-site checks](evidence/ms6/decision.json) reject every learned candidate for dynamics. Combining the data has little effect on typical force error. The fixed per-fragment charge baseline cannot capture charge redistribution and provides no support for electrical-response claims. Rejecting the deployment candidates leaves the matched learned-versus-teacher timing and production transport gates closed.

### Frozen baseline scaling

All nine frozen MACE-MPA-0 FP64 LAMMPS runs completed 2,000 steps of 0.5 fs after warmup. Repeated cells preserve whole ions and density. Each size uses the same start per chemistry before tiling, so the figures measure speed rather than equilibrium size effects. The [raw timings](evidence/ms6-md.json) include initial data hashes, sampled energy excursions, bond checks and device indices. Peak memory is the PyTorch allocated high-water mark. Force timing averages 100 stationary CUDA graph replays. Full timing includes force evaluation, integration, neighbor handling and transfers. Both GPUs are workstation RTX A6000s.

| Salt | Pairs | Atoms | Force ms | Full ms/step | ns/day | Peak GiB | Rebuilds |
|---|---:|---:|---:|---:|---:|---:|---:|
| EMIM–BF₄ | 8 | 192 | 57.98 | 58.56 | 0.738 | 0.80 | 212 |
| EMIM–BF₄ | 16 | 384 | 110.20 | 111.63 | 0.387 | 1.54 | 227 |
| EMIM–BF₄ | 32 | 768 | 217.68 | 220.56 | 0.196 | 2.98 | 253 |
| EMIM–TFSI | 6 | 204 | 56.50 | 57.16 | 0.756 | 0.76 | 216 |
| EMIM–TFSI | 12 | 408 | 107.80 | 109.23 | 0.396 | 1.45 | 235 |
| EMIM–TFSI | 24 | 816 | 212.65 | 214.98 | 0.201 | 2.79 | 250 |
| BMIM–BF₄ | 8 | 240 | 74.95 | 75.66 | 0.571 | 1.02 | 240 |
| BMIM–BF₄ | 16 | 480 | 145.09 | 146.95 | 0.294 | 1.98 | 241 |
| BMIM–BF₄ | 32 | 960 | 290.68 | 294.09 | 0.147 | 3.85 | 257 |

Peak sampled energy excursions were below 0.044 meV/atom. These are generator timings only. They establish neither a speedup for a compact ionic-liquid model nor suitability for transport simulations.

### Transport gate

No learned model qualified. The [transport analysis](transport.py) requires externally verified equilibration, sampling, stress and model confirmation, at least two independent starts at each of two sizes and consistent state points. Use unwrapped ion centers of mass in meters, velocities in m/s, volume in m³, mass in kg, sampling intervals in seconds and all three off-diagonal total stress components in Pa. The charge current is the sum of whole-ion COM velocities times their integer formal charges in coulombs. This excludes electronic response. The analysis compares Green–Kubo integrals at two lags and reports between-start standard errors, with the MSD slope evaluated over a specified lag window. Confirm a plateau, convergence of block statistics and size dependence before interpretation. Synthetic tests cover arithmetic and eligibility checks only. No diffusion, viscosity or conductivity estimates were produced for the molecular systems.

### Reserved BMIM–TFSI test

**Decision.** The frozen joint model failed the [unseen ion-pair test](evidence/ms6-blind.json). Both ions appeared in training but never together. The energy origin used the sum of the EMIM–TFSI and BMIM–BF₄ training origins per pair minus the EMIM–BF₄ training origin. Two 240-atom packings passed the structural screen before four static evaluations. During preparation, a distance-preservation check caught periodic aliasing on the long BMIM chain. Using contiguous Packmol molecular coordinates for rigid rotations resolved the issue before sampling. Intermolecular distances still use periodic images. No model parameters or selection criteria changed.

Energy RMSE was 6.43 meV/atom. Force-component RMSE was 0.294 eV/Å, with atomic P75, P95, P99 and maximum errors of 0.571, 0.995, 1.298 and 1.797 eV/Å. Sulfur showed the largest species RMSE at 0.474 eV/Å. No new-element or production transfer claim is supported. Do not reuse this test to choose a model revision.
