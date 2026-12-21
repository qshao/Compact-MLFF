# Molten salts and ionic solvents · MS1–MS6

**Research question:** Can a compact force field preserve the structure, forces and electrical response of ionic liquids while remaining fast enough for large-scale LAMMPS simulations?

**Status** · All six screening studies finished. See [decisions and limits](RESULTS.md), [local instructions](README.md) and the [transfer protocol](TRANSFER_PROTOCOL.md). The sections below preserve the original study design. The eight-hour pilot applied only to MS1.

| Stage | System | Decision |
|---|---|---|
| [MS1](#ms1) | Molten NaCl | Can we generate diverse liquid configurations and converged GPU DFT labels overnight? |
| [MS2](#ms2) | Molten NaCl | Which compact ionic model best balances accuracy, stability and speed? |
| [MS3](#ms3) | LiCl–KCl | Does the model interpolate to an unseen composition? |
| [MS4](#ms4) | MgCl₂ | Does explicit polarization improve predictions enough to justify its cost? |
| [MS5](#ms5) | Choline chloride–urea | Can the model describe both ionic coordination and hydrogen bonding? |
| [MS6](#ms6) | Molecular ionic liquids | What transfers across ion combinations and system sizes? |

## Shared research protocol

1. Generate structures with a frozen pretrained MLFF or validated classical MD. Screen the generator for each new chemistry. Use periodic GPU Quantum ESPRESSO single points for reference labels. No AIMD trajectory or foundation-model training is planned.
2. Split by independent starting trajectory, composition or thermodynamic state before selection. Keep perturbed descendants with their parents. Use training data for coverage scores, error-driven selection and energy offsets. Reserve validation for development comparisons. Never use frozen final labels for training, early stopping, model selection or offset fitting.
3. Select diverse environments using species, distances, angular correlations, coordination and contact statistics. Compare these with learned embeddings. Preserve ordinary liquid configurations alongside rare, physically plausible ones. Apply the [water data preparation lessons](../latent_water/DATA_PREPARATION.md) without inheriting water-specific thresholds.
4. Record reference settings, units, hashes, seeds, rejected configurations, GPU time and completed labels. Use one intensive workload per physical GPU. Submit long jobs through persistent user services with disk logs and checkpoint recovery.
5. Before comparing models, record the intended domain and numerical tolerances for energy, force, stability, response and throughput. Report energy error per atom, force-component RMSE, species-resolved atomic vector P75, P95, P99 and maximum, and simulation failures. Evaluate smoothness and time-step sensitivity using the [landscape checks](../latent_water/SMOOTHNESS.md).
6. At each stage, save a decision report with raw measurements and limitations. If the gate fails, identify whether to revise sampling, reference settings or the model before extending the claim. A completed simulation alone does not qualify a potential.

<a id="ms1"></a>
## MS1 · Generate and label molten NaCl

**Objective.** Obtain the first auditable salt dataset and measure the cost of a converged label. Follow the [detailed overnight plan](OVERNIGHT.md) for the schedule, convergence criteria, restart rules and failure handling.

| Pilot setting | Proposal |
|---|---|
| Periodic system | 32 Na and 32 Cl, 64 atoms total |
| Nominal state | 1,150 K, 1.515 g/cm³, cubic edge 12.703 Å |
| Sampling | Four independent melts near 1,800 K, then liquid branches at 1,150–1,350 K and density variations up to ±5% |
| Generator | Frozen MACE-MPA-0 through ASE, subject to a liquid sampling check |
| Reference | GPU Quantum ESPRESSO 7.6, PBE PAW, energy and all atomic forces |
| Budget | Eight hours, up to 48 accepted configurations including eight validation frames at the full budget |

GPU 0 generates the initial structures while GPU 1 prepares QE and times the first available liquid frames. Once generation and convergence checks pass, both GPUs process independent single points. Set the affordable batch size from measured throughput. Use the first training batch to guide a second round of diverse selection.

**Deliverables.** Save the split manifest, trajectories, selected IDs, QE inputs and outputs, labeled structures, rejection log and cost report under `runs/molten_salt/nacl-001/`.

**Gate.** Confirm liquid behavior, converged cutoffs and k-point sampling, consistent units and atom order, and split isolation. Fewer than 12 accepted labels support a feasibility report only. Above that floor, inspect coverage before deciding whether to fit a pilot or collect more labels.

<a id="ms2"></a>
## MS2 · Build the compact NaCl hybrid

**Objective.** Establish the simplest model that reproduces the NaCl reference data and supports stable dynamics.

- Replace H/O-specific encoding, bonding terms, routing and topology checks with Na/Cl species features, short-range repulsion and smooth coordination descriptors.
- Compare a local baseline, a model with formal ionic charges and periodic electrostatics, and a variant with environment-dependent charge corrections constrained to conserve total charge. Test dispersion separately. Derive all forces from the same scalar energy.
- Hold the split, optimizer budget and random seeds fixed across comparisons. If errors cluster in sparse environments, compare new labels against an equal budget of ordinary labels.
- Verify forces against finite differences and the LAMMPS callback against the reference implementation. Run matched 2,000-step throughput tests at 64, 128, 256, 512 and 1,024 atoms with the same device and precision per size. Use separate, longer independent simulations for structural and transport claims.

**Deliverables.** Model definitions, training recipes, checkpoints, accuracy and tail-error tables, partial radial distribution functions, coordination statistics, NVE drift and LAMMPS throughput.

**Gate.** Advance a model only if it meets the predeclared validation and stability limits. Report any speed advantage against a matched baseline at the achieved accuracy. If none passes, retain the results and revise MS1 or MS2.

<a id="ms3"></a>
## MS3 · Test LiCl–KCl composition transfer

**Objective.** Determine whether the ionic architecture generalizes across mixtures after introducing Li and K.

- Define composition as the Li fraction among all cations. Start with 0%, 25%, 50%, 75% and 100% Li. Reserve the entire 50% composition for a blinded interpolation test. Confirm each sampled state is liquid.
- Maintain one Cl per monovalent cation. Choose compatible pseudopotentials and converge the reference settings for the new species. Fit any element-specific energy offsets on training compositions alone.
- Compare a pooled model against composition-specific controls where data permit. Track Li–Cl and K–Cl coordination, like-ion correlations, species-resolved forces and diffusion with uncertainty.

**Deliverables.** Composition-resolved dataset, model comparisons and an unseen-mixture report.

**Gate.** Freeze the model before opening the reserved composition. Report interpolation separately from within-composition accuracy. If the test informs a revision, reserve a new independent confirmation set.

<a id="ms4"></a>
## MS4 · Resolve polarization in molten MgCl₂

**Objective.** Determine whether long-range field response adds predictive value beyond geometry-dependent charges.

- Generate neutral cells with two Cl per Mg. Sample distinct coordination states and bridging chloride environments. Verify reference settings specifically for Mg.
- Compare fixed ionic charges, locally predicted charge corrections, field-conditioned response and damped induced dipoles. Use a converged mutual-polarization calculation as a comparator if feasible.
- Construct paired configurations with similar first shells and different surrounding ionic arrangements. Compare DFT force changes on the central environments. Add independent electronic-response targets only after verifying the periodic reference method.
- Test short contacts, polarization stability, solver convergence, energy conservation and the additional cost per MD step. Distinguish polarization at fixed ionic charge from net charge transfer.

**Deliverables.** Paired response dataset, response-error and stability measurements, and cost per polarization update.

**Gate.** Retain additional polarization machinery only if it improves independent response tests without unacceptable force tails, unstable dynamics or throughput loss. Latent charges alone do not validate physical charge populations.

<a id="ms5"></a>
## MS5 · Extend to a deep eutectic solvent

**Objective.** Model dry choline chloride–urea at an initial 1:2 molar ratio and test coupled ionic and hydrogen-bond environments.

- Introduce C, H, N and O chemistry alongside chloride. Select a cell with intact molecular stoichiometry and adequate periodic dimensions. Check molecular conformations and hydrogen-bond networks before selecting DFT frames.
- Cover chloride–donor contacts, urea orientations, choline conformers and competing coordination motifs. Decide explicitly whether proton transfer is in scope. Keep water contamination and deliberate hydration in separate datasets.
- Compare continuous intramolecular terms and learned local interactions under the same electrostatic model. Monitor bond integrity, dihedral distributions, hydrogen-bond lifetimes and species diffusion. Evaluate density only after validating stress and pressure coupling.

**Deliverables.** Molecular sampling and labeling protocol, motif-resolved errors, structural comparisons and a documented domain of validity.

**Gate.** Require transfer across independent conformers and liquid starts with no unexplained molecular fragmentation. Report transport only after demonstrating sufficient sampling.

<a id="ms6"></a>
## MS6 · Test molecular ionic liquids and large-system deployment

**Objective.** Establish the limits of chemical transfer and practical LAMMPS performance.

- Begin with [EMIM][BF₄] and [EMIM][TFSI]. Validate reference settings for each added element. Compare separate fits with joint training. Testing transfer to a genuinely unseen ion pairing requires additional cations and a reserved combination whose individual ions occur in training.
- Assess flexible conformations, ion pairing, local coordination and charge response. Use independent equilibrated trajectories for diffusion, viscosity and conductivity, with finite-size checks, uncertainty estimates and an explicitly defined charge-current model.
- Scale by whole ion pairs at fixed composition and density. Report atom counts, time per step, ns/day, measured GPU memory, neighbor rebuilds and failures against matched baselines. Separate force-only timings from full MD.
- Package supported checkpoints, input examples, provenance, reproducible tests and limits for end users. Keep failed cases and out-of-domain systems visible.

**Gate.** Publish performance claims only for tested chemistries, state points and hardware. Distinguish interpolation, unseen combinations and new-element retraining. Require independent confirmation before recommending production use.
