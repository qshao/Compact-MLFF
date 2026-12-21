# Release engineering review · 1.0.0rc15

The review covered the study lifecycle, data roles, extension points, restart records, portable installation, optional integrations, licensing and release contents. The findings below distinguish implemented safeguards from remaining work. This is a software review with regression tests. It does not certify the scientific accuracy of the estimators.

| Area | Finding and change | Residual limitation |
|---|---|---|
| Entry points | Standalone GPU help originally resolved the workstation at import. The installed command now parses options first. Portable source discovery recognizes the package tree | GPU execution still needs a configured host. Keep the wrapper and historical CLI aligned |
| Portability | Historical profiles referenced private paths. Staging copies selected sources, public docs, synthetic tests and a template into a fresh directory | Historical workflows and datasets are outside the portable examples |
| Selection | Ranking was distributed across four internal decisions. Installed named scorers now share a typed interface and finite-score checks | Policies are trusted Python. Version 1 covers ranking only |
| Reproducibility | Contract includes plugin module fingerprints. Saved reports expose policy identity. A fixed benchmark rejects policy overrides | Pin the full environment separately. Old interrupted runs require original code |
| Data separation | Input roles and group checks precede fitting. Confirmation consumes a frozen winner. Development validation can guide sampling | Group names cannot establish physical independence. Review source trajectories |
| Export | Failed gates withhold the model. Bundle verification rejects internal symbolic links and checks contents and model digest | Checksums detect changes against a trusted manifest. They do not authenticate the publisher |
| Cost | Label counts and relative cost limits bound acquisition | These estimates do not cap elapsed time, memory or financial costs |
| Testing | Portable tests cover generation, scoring, restart, integrity, deployment, comparison and failure cases. CI builds the wheel through the source distribution | Local validation targets Linux Python 3.11. Hosted CI and separate GPU installations require further testing |
| Licensing | MIT metadata, CURATOR notice, wheel hashes and external dependency boundaries are documented | LES redistribution remains unresolved. No external software or trained artifacts are included |

## Maintainer checklist before publication

Review the exact portable archive, notices, authorship and public repository location. Confirm installation and tests on supported platforms. Review the draft announcement and manuscript against the underlying evidence. Keep scientific result claims tied to their original experiments. No workflow in this release publishes packages.

## Second review and modularization

The public Python entry point is [compact_mlff.api](API.md). Policy validation, examples, chemistry, shortlisting, model trials, native adapters, export, comparison metrics and replay now have separate modules. Existing study imports used by the examples and archived scripts remain available.

| Finding | Change and test |
|---|---|
| A replay could exceed the relative cost ceiling while remaining under the call limit | Each arm reserves initial training and validation costs before calculating additions. Tests exercise one funded addition and no remaining budget |
| A system named config overwrote a geometry job's configuration hash | Pool and probe digests use separate keys. Regression checks both input hashes |
| A matching checkpoint could have a passport from another study | Audit checks contract, scope, domain, methods, plugins, thresholds, winner and status. The test replaces a passport and rebuilds both inventories |
| Candidate metadata could name a file outside its trial | Payload paths must stay in the trial directory. Tests cover parent traversal, absolute references and external directory links |
| An interrupted job could create a new empty directory on an invalid resume | Missing contracts fail before directory creation. Concurrent fresh runs use exclusive creation |
| A reserved ancestor could be hidden by nested data folders | Exact reserved directory names are checked above the immediate parent too. Data roles and provenance remain mandatory |
| Equal-sized structures with different elements could be classified as duplicates | Generation and MD compare element inventories before distance fingerprints |
| Optional native training expected a missing LES recipe | The portable tree carries the charge-only settings. No external LES code or weights are supplied |

The review used source inspection, static checks and local tests. It did not execute every hardware path. Some legacy research modules still have unused imports, implicit zip length handling and loop-scoped simulation callbacks flagged by static analysis. These are outside the supported portable study path. Use only trusted local configurations, plugin distributions and checkpoints. A party able to change all records can replace the complete evidence chain.

## Checks added since 1.0.0rc3

The [evidence summary](RESULTS.md) covers stored-data replay, matched acquisition costs, the portable importer, interruption recovery, model rollback and abstention. The local Linux Python 3.11 wheel passed 129 tests. Device-lock tests used local file locks. The new portable examples used synthetic labels. The [DFT supervision proposal](DFT_SUPERVISION.md) is a research plan.

## Scientific campaigns in 1.0.0rc6

The [campaign](SCIENCE.md) uses a separate conservative model grid and development-only qualification protocol. Its tests cover isolated dipoles, periodic stress, selection independence from validation labels, grouped replay, model reload, reference overlap rejection, interrupted stages, regression gates, budget checks and altered evidence. The numerical consistency checks cannot establish equilibrium or transfer to new thermodynamic states.

## Automatic training in 1.0.0rc7

Tests exercise parameter limits, interrupted training, immutable inputs, teacher ancestry, disjoint groups, selection under perturbed validation labels, withheld export, model reload, conservative derivatives, timing and independent confirmation with a synthetic potential. The [GPU pilot](AUTO_WATER64.md) used stored labels. Optional native teachers require separate integration testing.

## Native runtime in 1.0.0rc8

The initial minimum-image implementation rejected a small periodic fixture. The revised implementation enumerates all potentially interacting images for short cell heights. Tests cover skew cells, image shifts, small cells, isolated geometries, partial boundary rejection, malformed files, electronic state, model derivatives, compiled timing and verification of runtime decisions. Native execution remains optional. The same-platform shared object must be built locally from trusted source.

## Acceleration checks in 1.0.0rc10

The CUDA path retains indices and image shifts until neighbor-list invalidation and reconstructs edge vectors on device. The OpenMM adapter assembles each water molecule in one periodic image before evaluating exceptions. This changes the physics fingerprint. Recheck old reference energies and residuals if molecules crossed periodic boundaries. The [cuPotential test](ACCELERATORS.md) uses a separate process and keeps the original physical model and numerical limits fixed.

## Monitored campaigns in 1.0.0rc11

The pair plugin and the development revision controller are opt-in. The [campaign guide](CAMPAIGN.md) records supported models, timing scope, restart behavior and scientific limits. The two-rank CPU checks cover global energy, ghost forces and configurational pressure. Single-GPU execution passed on GPU 1 for 192 and 1,536 atoms. Multi-GPU performance and new QE acquisitions require separate evidence.

## Single-GPU development in 1.0.0rc12

Resident integration, independent synthetic calibration groups and the live one-label QE rollback are documented in the [single-GPU guide](SINGLE_GPU.md). The water calculation has unresolved floating-point warnings. No application qualification changed.

## rc13 audit

The review covered the new sampling, dataset, polar-model and native execution paths. The campaign now distinguishes parity rejection from execution failure, verifies restart and model identity and checks stability at accepted boundaries. Volume moves use the actual box origin. Invalid barostat intervals are rejected by both interfaces. Group and structure checks restrict historical preferences. Tests cover charge conservation, rotation, finite-difference force and strain, auxiliary supervision, disconnected windows, precision rejection and manifest changes.

The water64 development replay selected five of seven training frames with relative-energy supervision. Per-source force RMSE was 190.26 and 187.72 meV/Å. The separate three-step polar fit reached 637.68 meV/Å pooled. Baseline cross-source errors exceeded 749 meV/Å. These results do not support a generalization claim. Single-GPU NVE endpoint position differences stayed below 5 × 10⁻¹⁴ Å versus CPU at 192 and 1,536 atoms. Short tilted NVT/NPT restarts and a 5,184-atom NVE restart passed. Long-run ensemble fidelity remains open.

## rc14 audit

The project runner records group boundaries, proposed structures, timing controls, model-specific tuning and sampling checks. Portable release qualification exercises a synthetic recipe, reloads it and rejects a modified model. A controlled interruption on CPU resumed from a committed LAMMPS restart. The water64 replay returned STOP_TOPOLOGY at step 600 despite cumulative energy drift below 0.01 meV/atom. The workflow preserves the failed endpoint. This demonstrates why energy drift alone is an incomplete stability criterion.

The rc14 CUDA source compiled on the workstation. No GPU performance claim follows from the build. The single-rank message path has CPU LAMMPS evidence. The new polar mode uses CPU neighbor construction and a dense device solve. The project guide describes the distinction between software qualification, development selection and independent application acceptance.

## rc15 audit

The [repair guide](REPAIR.md) describes the development gates. Regression cases cover boundary wrapping, hydrogen sharing, electronic state cache changes, analytic force derivatives, pruning across the three neural families, skin selection and altered replay evidence. The synthetic solid exercised acceptance and rollback. The water incident remains a retrospective stress test. GPU kernel compilation alone gives no evidence of speedup or parity.

The [rc15 verification record](RC15.md) includes the installed-package test counts and the subsequent GPU 1 numerical checks. The rc14 GPU parity checks also completed after the initial build review.

## Post-rc15 code review

This source revision keeps the rc15 version metadata. Record the Git revision with a run. The original rc15 archives predate these fixes. Existing completed evidence can be verified offline. Use a fresh directory after upgrading when a checkpoint binds the original source files.

| Area | Changes and regression coverage |
|---|---|
| Electronic state | ASE cache checks now account for charge, spin, constraints and changes to the dipole origin, including an in-place edit. Both native training adapters check the supplied water structure before MD. |
| Development inputs | The direct loader checks split, subset and scope metadata before fitting. The stored reference reader rejects an explicit failed convergence flag, malformed forces and nonfinite labels. A legacy singular force array is exposed to ASE consumers. Missing convergence metadata in a legacy study still requires independent review. |
| Neural selection | Verification recomputes group membership and aggregate tuning metrics, checks the model and architecture at each rung and requires compression evidence. SQLite connections close after reading or committing trial history. |
| Dynamics | Verification checks segment settings, binary and model identity, initial structure, repair eligibility and selected payload. The neighbor skin comparison measures the improvement threshold against the common baseline. Replay output must be outside the source campaign. |
| Evidence | Shared readers reject nonfinite JSON numbers. Inventory creation rejects internal symlinks. Transfer receipts must agree with the locked tuning choice and retain development scope. Checksums require a trusted original. |

The neural policy and decision logic are in auto.policy and auto.decision. The runtime separates campaign_config, campaign and campaign_audit. The study CLI delegates persistent GPU submission to study.submission. The shared ASE state checks are in study.calculator. Existing user commands remain available.

The regression checks cover CPU code and the CPU LAMMPS plugin. This review adds no GPU performance or scientific accuracy evidence. Legacy MACE exports still require trusted model and checkpoint inputs.

## Ionic extension review · December 2026

| Area | Change and check |
|---|---|
| Grouped fitting | Reject missing, nonfinite and multidimensional fold IDs before allocating residuals. Share normalized ridge equations between the unconstrained fit and contact projection. Test feasible and contradictory dependent contact rows. |
| Record integrity | Hash and parse the same bytes. Reject duplicate JSON keys and nested symbolic links. Publish immutable records through atomic hard links and exercise two concurrent writers. The study directory must support same-directory hard links. |
| Liquid diagnostics | Accumulate pair distributions in bounded chunks and unwrap increments one frame at a time. Compare with exhaustive distances in a skewed periodic cell. Pair evaluation remains quadratic in atom count. |
| Calculator | Separate the ASE interface and geometry basis from campaign scripts. Validate the kernels, coefficient dimensions and charge state. Check a finite-difference force and compare every frozen prediction. |
| Water MD | Apply the same local topology check at initialization and completion. Remove a stale unresolved function call, unused variables and imports. Bind each PME interpolator to its own derivative function. |
| Packaging | Keep optional research inputs outside the wheel. Verify the public evidence and run the [ionic checks](IONIC.md) in CI. |

The original frozen calculations remain the reference. Replaying their values tests implementation consistency. It cannot establish accuracy on new systems or replace fresh GPU performance measurements.
