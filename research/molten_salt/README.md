# Molten salts and ionic solvents

**[Campaign results and decisions](RESULTS.md)** · All six screening studies finished. No model has production clearance.

See the [MS1–MS6 roadmap](MS1-MS6.md), [MS1 plan](OVERNIGHT.md) and [MS2 screening protocol](MS2_PROTOCOL.md). Research results are provisional until supported by independent reference calculations. This directory contains research drivers for the current workstation.

## MS1 · NaCl

* The [sampler](melt.py) uses a frozen MACE-MPA-0 model, ASE Langevin dynamics, FP32 cuEquivariance and fixed-capacity CUDA graphs. The 6 Å neighborhood is rebuilt at every step using the cubic minimum image. The sampler aborts on overflow and compares energies and forces with the original calculator at selected steps. Independent seeds start from cubic rocksalt. Every 500 steps the current geometry, momentum and random state are checkpointed. The protocol pins the sampler source, model and state point.
* [Selection](selection.py) screens melting using the mean amplitude at the original axial rocksalt reciprocal vectors, center-corrected displacement, nearest counterion exchange, minimum contact and temperature. Screening limits are 0.4 maximum order, 3 Å² minimum mean squared displacement, 30% minimum exchange, minimum separation above 1.45 Å and mean temperature within 20% of target. A separate 100-step NVE probe at step 10,000 must stay within 2 meV/atom. These are engineering screens. They do not establish long-term equilibrium.
* Four 2.5 ps blocks per production segment provide [structural summaries](structure.py) including normalized radial distributions and coordination within 3.5 Å. The validation branch is 7404. Each of the other three contributes to training. Candidate fingerprints use sorted species-resolved distances. Screened distorted descendants are confined to the second training round. Selection uses aggregated species-specific radial and angular features, a 250 fs separation per trajectory and a balanced farthest-point rule. Round two adds a kernel estimate of training residual risk to normalized descriptor distance.
* [Single points](reference.py) use periodic neutral PBE, fixed occupations, the pinned QE 7.6 GPU image and explicit Na and Cl PAW checksums. [Pilot comparisons](pilot.py) test 68/480 and 85/600 Ry on two different training states, and a 2 × 2 × 2 grid against Γ on the nominal state. Log stderr separately so a runtime diagnostic cannot split a force line. [XML checks](audit_qe.py) compare the second recorded representation of the energy and all forces. They verify parsing and numerical agreement, not DFT accuracy.
* [Label workers](campaign.py) share exclusive frame locks and atomic result records. [Export](dataset.py) checks IDs, geometry, hashes and extxyz round trips. Frozen-model predictions stay separate from QE labels. [The downstream worker](after.py) waits for the entire label manifest before exporting and fitting.

The working directory for data is `runs/molten_salt/nacl-001` under the framework root. Service logs are under `runs/molten_salt/logs`. The launchers depend on the local MACE and ASE environments, GPU leases, systemd user services, Docker runtime and QE settings in `configs/gpu_engines.yaml`. The local [NaCl results](NACL_RESULTS.md) include the training and development data and a checkpoint example. Vendor weights and PAW files remain external.

## MS2 · Compact ionic model

[Ion model](ion_model.py) uses a smooth core, species-pair radial features and rotationally invariant local moments up to angular order two, with a 5.8 Å cutoff. In NaCl the local basis has 372 coefficients. Electrostatic variants include a smoothly tapered real-space erfc complement and reciprocal PME with Gaussian width 1 Å. A bounded coordination signal, centered over all atoms, optionally adjusts the formal ionic charges while preserving cell neutrality. The dispersion ablation adds a Gaussian-smoothed periodic inverse-sixth-power kernel with signed fitted species-pair coefficients. Its coefficients are regression parameters, not measured physical C6 constants.

[Regression](ion_fit.py) builds energy and negative coordinate-gradient columns. At fixed geometry the Coulomb energy is quadratic in the response amplitude, so three evaluations recover the polynomial for all trial amplitudes. Energy offsets, feature normalization and linear coefficients are fitted separately inside each training fold. The score averages held-out-melt force component MSE plus 16 times squared per-atom energy error. The validation branch is opened after selection. [LAMMPS measurements](salt_md.py) use fixed-cell FP64 dynamics with reference checks at startup, after warmup and after timing. The MACE comparison uses the frozen MPA checkpoint, also in FP64.

## Local commands

Run the following from the framework root. Use a fresh job name on each restart. Keep identifiers and files of the original campaign intact. Launch a new campaign in a separate output tree.

```bash
export PYTHONPATH="$PWD/src:$PWD/runs/latent/lib:$PWD/research/molten_salt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m pytest -q research/molten_salt
bash research/molten_salt/service.sh 1 init reference.py
bash research/molten_salt/service.sh 0 melta melt.py 500 7401
# After checkpoint 500
bash research/molten_salt/service.sh 0 meltc melt.py 20000 7401 7402 7404
bash research/molten_salt/service.sh 1 meltb melt.py 20000 7403
# The two pilots wait for their corresponding liquid inputs
bash research/molten_salt/service.sh 1 nominal2 pilot.py nominal
bash research/molten_salt/service.sh 0 compressed2 pilot.py compressed
bash research/molten_salt/service.sh 0 labels0 campaign.py
bash research/molten_salt/service.sh 1 labels1 campaign.py
bash research/molten_salt/service.sh 0 post after.py
```

### Later-stage input preparation

[Candidate cell builders](salts.py) cover LiCl–KCl, MgCl₂, choline chloride–urea, and the EMIM and BMIM salts of BF₄ and TFSI. Trial densities initialize the cells. They are not predictions or equilibrated reference values. The 1,100 K LiCl–KCl estimates use ideal volume mixing with starting endpoint densities of 1.41 and 1.4945 g/cm³, guided by [LiCl data near 1,090 K](https://ir.library.osaka-u.ac.jp/repo/ouka/all/26399/ISIJI46_03_0400.pdf#page=7) and [KCl data at 1,100 K](https://nvlpubs.nist.gov/nistpubs/Legacy/NSRDS/nbsnsrds61p2.pdf#page=72). Molecular builders require RDKit, ASE and Packmol 21.2.3 with periodic packing. They store fragment charges and bond identities separately from nuclear positions. Use molecular conformer ensembles and equilibrate before considering DFT labels. The 50% Li composition and BMIM–TFSI pairing are reserved from model selection.

[PAW preflight](preflight.py) checks metadata, neutral stoichiometry, atom counts and geometry hashes. The [input inventory](evidence/stage-inputs.json) records the trial cells and lower cutoff bounds. A small-cell flag means that the original NaCl minimum-image sampler cannot be reused directly for a 6 Å neighborhood. Require an image-aware graph. Stage-specific convergence and liquid checks remain mandatory before fitting.

### Initial records

[MS1 melt records](evidence/melts.json) include the four checkpoint manifests, independent finite-time trajectory diagnostics, pressure estimates from the frozen teacher and sampled direct-versus-replay checks. The teacher pressures are positive at all four volume-constrained state points. They are not ambient-pressure liquid predictions. [Cutoff comparisons](evidence/cutoffs.json) separate absolute energy shifts from the relative shift between two states. The latter uses the difference of the two energy shifts. The public water and local salt experiments use different checkpoints and different chemistries.

### Transfer and response experiments

The [transfer protocol](TRANSFER_PROTOCOL.md) defines the later pilot gates. [Image-aware sampling](mixtures.py) supports small cubic cells wider than √2 times the model cutoff. The [inorganic screen](liquid.py) reads complete trajectory blocks before [chemistry-specific QE convergence](stages_qe.py). The [dipole prototype](polarization.py) implements Gaussian-damped periodic induction. Numerical tests on perturbed crystalline geometries check gradients and convergence. These tests alone cannot show an accuracy improvement on liquid DFT data.

The [coverage diagnostic](coverage_salt.py) compares nearest-selected training distances using geometric features and frozen invariant MACE features. The latter are computed on CPU and excluded from the selection rule. The [qualification driver](qualify.py) freezes model parameters and checks training-set energy derivatives before permitting a fresh NaCl confirmation trajectory.

### Execution and recovery

Use the original campaign identifiers only for an identical restart. [Pipeline](pipeline.py) waits for the complete MS1 manifest, runs the separate verification and MS2 checks, and starts endpoint convergence. [Dispatch](dispatch.py) coordinates the independent LiCl–KCl and MgCl₂ pilot datasets. [Mixture regression](mixture_fit.py) and [the MgCl₂ comparison](mg_response.py) keep paired descendants and development starts separate. The [reserved mixture driver](blind_mixture.py) requires a frozen pooled fit and four within-composition reports. [Solvent sampling](solvent.py) relaxes independently packed cells before dynamics. The [molecular screen](solvent_screen.py) is required before using the [fit driver](solvent_fit.py).

On 2026-12-19 the systemd user manager received SIGKILL. Two unfinished QE attempts were abandoned and preserved. The failed manager could not start new units. The [launcher](service.sh) now falls back to a detached user-owned tmux session on the private `molten-salt` server when the user manager is unavailable. Disk logs and GPU leases remain the same. The detached shell writes a separate exit-status file on normal termination. Use `tmux -L molten-salt list-sessions` and inspect `runs/molten_salt/logs`. A host reboot or process kill can still require a checkpoint restart. [The incident-specific restart](resume.py) assumes a verified NaCl freeze and complete confirmation trajectory. It must never be used to start a second copy of an active worker.

### Molecular scope

The first 500-step probes used `sampling-001`. Separate production campaigns in `molecular-001` start from fresh relaxation, preserving the probes. EMIM–TFSI input seed 8406 was rejected for an interfragment heavy-atom collision during relaxation. The replacement uses packing seed 8506 with identical density, chemistry and contact limits. [The scheduler](solvent_pipeline.py) separates probing, sampling and reference work. [The molecular baseline](molecule_model.py) uses fixed per-fragment charge sums distributed over heavy atoms, smooth radial and angular features and optional explicit bond and angle terms. This model has no charge-transfer or mutual induction capability. [The molecular LAMMPS driver](solvent_md.py) requires an accepted validation screen for a learned model, checks callback parity and tracks GPU allocator peaks separately from trajectory timing. Numerical testing of the CPU fixed-mesh implementation is insufficient to claim GPU performance.

The second failed EMIM–TFSI packing and [CPU replays](inspect_solvent.py) motivated [rigid repacking](prepack.py). Trial 8606 translates and rotates intact ions from 8506 before unrestrained energy minimization. The new validation directory is `molecular-002/emim-tfsi/9503`. The [liquid records](evidence/liquids.json) cover all ten inorganic training and development melts. Pilot decisions are archived for [LiCl](evidence/licl-convergence.json), [KCl](evidence/kcl-convergence.json), [MgCl₂](evidence/mgcl2-convergence.json) and [reline](evidence/reline-convergence.json). [Molecular work scheduling](ion_queue.py) shares jobs between devices using per-system claims. A busy external device can extend wall time.

### Reproduce the development evaluations

The [independent reader](verify_studies.py) verifies the development manifests and recomputes force-component RMSE, maximum vector error and energy RMSE using the saved models. No GPU or DFT executable is needed for this check. The study requires the framework Python dependencies, NumPy, ASE, SciPy, PyTorch and torch-pme. The local environment uses torch-pme 0.6.0. From the framework root run

```bash
export PYTHONPATH="$PWD/src:$PWD/research/molten_salt:$PWD/runs/latent/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
.venv/bin/python research/molten_salt/verify_studies.py
.venv/bin/python -m pytest -q research/molten_salt
```

Use a fresh shell for GPU work. The study archives contain research fits, including rejected candidates for audit. No checkpoint has production clearance. The local machine retains full reference inputs, engine logs, independent XML files, trajectory chunks and final labels under `runs/molten_salt/`. The verification path intentionally excludes the blind labels.

[MS7–MS12 continuation and MS8 data selection protocol](MS7-MS12.md)
