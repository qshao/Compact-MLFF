# Automated physical model search and revised acquisition

December 21, 2026 · [Prior MS7 comparison](MS7_MS8_RESULTS.md) · [Roadmap](../molten_salt/MS7-MS12.md)

## Decisions and scope

The two binary salts use their existing 256 training frames each. All selection, including energy offsets, stays inside training. Independent confirmation and final holdout data remain sealed. This is an exploratory development study. Earlier results on this pool informed the parameter ranges and the acquisition rules. A passing diagnostic does not confer production clearance.

### MS7.5 · Learn physical parameters by variable projection

[Physics terms](auto_physics.py) distinguish cation–cation, cation–chloride and chloride–chloride pairs in that order. The smooth core is the sum over unordered pairs of amplitude times exp(decay × (sum of core radii − 0.25 Å − distance)), tapered from 3.4 to 4.5 Å. Scaling all pairs by one at decay 7 reproduces the previous core. A common shift of the exponential origin is redundant with its amplitude and stays fixed.

[Search](auto_search.py) crosses 372 or 702 local coefficients, ridge 0.0001 or 0.001, decay 6, 7 or 8 per Å, and unit or fourfold emphasis on the top 5% of baseline atomic errors in the amplitude fit. NaCl allows local or formal PME. MgCl₂ also allows independent or three-iteration dipoles with PME. Dipole parameters, atomic radii, cutoffs, dispersion and basis centers are fixed. This makes 48 or 96 settings respectively. These are explicit research choices.

[Variable projection](../../src/compact_mlff/physics/projection.py) solves the inner linear ridge fit and its response to every physical column at once, centering only training energies. For fixed decay, mode and basis, residuals are affine in the three amplitudes. A bounded quadratic optimization uses grouped out-of-fold residuals to choose amplitudes in [0.05, 2] eV. Each fitted model must exert at least 0.25 eV/Å of separating force at 1.55, 1.70 and 1.82 Å on the closest pair of each type, displaced symmetrically from one original training frame per melt. These constraints apply to the refit on the input subset. The inner folds estimate prediction errors. Finite differences of energy columns use 0.00001 Å displacements.

Rank feasible settings by force RMSE/0.05 plus 0.25 × energy RMSE/5, 0.35 × vector P95/0.15, 0.35 × maximum vector error/0.5, and for MgCl₂ 0.35 × central response RMSE/0.025. Energies are in meV/atom and forces in eV/Å. A lower score wins. Width and module order break exact ties. Stability and inference cost are separate downstream checks. A failed check blocks promotion.

Four outer blocks hold out entire melts, including every perturbation. Within each remaining pool, use four grouped folds for model selection. Fit a separate all-training candidate for dynamics. The [matched controls](auto_control.py) repeat the prior 702-column choices and a scalar-amplitude search at fixed ridge and decay on the same outer blocks. The scalar solver intersects the contact bounds directly. It omits the aggregate if any fold is infeasible. Do not compare pooled RMSE here directly with the earlier leave-one-melt-out, equally weighted melt results.

### MS8 · Re-select before acquisition

The [replay](auto_acquire.py) starts from 32 labels within each of three held-melt blocks and three seeds. It selects the architecture and core using those 32 labels alone. Contact geometry probes can use unlabeled geometry from represented training melts. All methods share the frozen physical choice per start. They add eight labels per round through 64, keeping Mg parent and outer perturbation together. Each round refits the linear model. The smaller time-limited comparison uses the longest prefix affordable under 5,400 NaCl or 9,900 MgCl₂ historical seconds. These are successful pre-optimization QE runtimes. A prefix can cut a batch but never a pair.

Compare random, archived within-melt order balanced across melts, maximum committee component spread, a diversity and response score, and its cost-adjusted version. The latter two combine twice the rank of committee spread with ranks of nearest-geometry novelty and predicted error from the nearest three acquired units. Geometry includes distances and minimum-image formal field summaries. Mg adds central response spread, weighted threefold on the first pair of each batch. The cost variant divides merit by relative median time from five neighbors, clipped to [0.8, 1.25]. Only acquired costs enter this score. All schedules use the same preselected training pool, which limits what this comparison can establish.

The [constrained replay](auto_guard.py) holds the acquisition paths fixed and changes the main fit after every batch. [Contact-constrained regression](../../src/compact_mlff/physics/contact_fit.py) minimizes the normalized ridge loss subject to the same contact floor. It whitens the quadratic and solves the small dual through a QR factorization and nonnegative least squares. It verifies the final forces explicitly. The initial iterative dual implementation failed verification on one MgCl₂ path and was superseded. Committee members remain acquisition diagnostics. Neither their predictions nor the ordered replay measure prospective DFT performance.

## What changed

### Held-out melt blocks

The [static evidence](automated/static.json) records every selected setting and the matched comparison. Force errors below are eV/Å. The ordinary RMSE pools all ordinary atom components across the four outer blocks. The maximum is the largest single atomic vector error across those blocks. Stress denotes NaCl challenge and compression frames or MgCl₂ outer-shell partners.

| System | Choice | Ordinary RMSE | Worst ordinary | Worst stress | Paired response |
|---|---|---:|---:|---:|---:|
| NaCl | Previous quarter core | 0.03819 | 1.615 | 0.671 | — |
| NaCl | Learned shared amplitude | 0.03832 | 1.531 | 0.607 | — |
| NaCl | Automated search | 0.03982 | 2.046 | 0.313 | — |
| MgCl₂ | Previous original core | 0.05224 | 0.452 | 0.890 | 0.02232 |
| MgCl₂ | Automated search | 0.05820 | 0.350 | 0.411 | 0.02395 |

**Keep both previous models as controls.** The automated fits reduced stress maxima for both salts. Ordinary accuracy worsened on aggregate. The automated models improved pooled within-melt RMSE in 7/18 NaCl and 6/13 MgCl₂ melts. In NaCl, all three policies struggled on nacl-7608-14700-original. The training split explains why the MS7 ordinary maximum of 0.386 at leave-one-melt-out does not reproduce on these larger holdout blocks. For MgCl₂ two folds admitted no feasible shared amplitude in the search range. No fold was dropped to manufacture an average. Automated MgCl₂ clears the retrospective maximum gate but loses paired response accuracy. Neither chemistry qualifies for promotion.

The final full-data NaCl fit uses 702 local coefficients and amplitudes (1.294, 0.136, 2.000) eV with decay 7 per Å. Cl–Cl reached the upper bound. The final MgCl₂ fit uses 702 coefficients plus formal PME and three dipole iterations, with amplitudes (1.000, 1.177, 0.385) eV and decay 6 per Å. Both selected ridge 0.001 and unit tail weighting. A weakly identified parameter can remain near its initialization or reach a bound. These are regression parameters, with no claim of unique microscopic interpretation.

### Revised acquisition benchmark

Values are means across three paired draws on three held blocks. The same held melts recur across draws. “Mean maximum” averages nine per-test maxima. The time-capped columns use the original successful QE job durations. Each reported model used the constrained update. See [all values and initial fits](automated/static.json).

| Selection | NaCl RMSE at 64 | NaCl mean maximum | NaCl capped RMSE | MgCl₂ RMSE at 64 | MgCl₂ mean maximum | MgCl₂ capped RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.04478 | 0.647 | 0.04392 | 0.06914 | 1.256 | 0.07208 |
| Archived order | 0.04333 | 0.373 | 0.04384 | 0.07052 | 1.494 | 0.07181 |
| Uncertainty | 0.04330 | 0.341 | 0.04364 | 0.06829 | 0.853 | 0.06916 |
| Response and diversity | 0.04326 | 0.328 | 0.04364 | 0.06896 | 1.140 | 0.06986 |
| With predicted cost | 0.04329 | 0.363 | 0.04371 | 0.06897 | 1.145 | 0.06983 |

Unconstrained refits at 64 labels yielded attractive contacts in 18 of 45 MgCl₂ cases, even after initially constrained selection. The revised solver met the 0.25 eV/Å floor within numerical tolerance in all 528 refits, including intermediate steps and separate time prefixes. This guarantees the finite probe set only. It does not bound force errors elsewhere.

Keep uncertainty as the Mg acquisition benchmark. The response and diversity rule modestly improved Mg response over uncertainty (0.02665 versus 0.02689 at 64 labels) while its mean maximum was larger. For NaCl the diversity rule had the lowest mean maximum but the informed methods had similar routine errors. Do not enable cost weighting by default. Selecting the physics from only 32 initial labels produced worse absolute RMSE than the earlier fixed-physics pilot. That pilot benefited from choices informed by the broader data pool. The next prospective comparison should keep the prior model as a control and track contact failures after every refit.

### Candidate batch

[Candidate generation](auto_candidates.py) uses screened, existing training trajectories and selects frames at least 250 fs from labeled times. It scores local disagreement between the automated and previous fits. For Mg it scores disagreement in the change of central force under distant perturbation. Each selected parent comes from a different training melt within its salt. No DFT labels were generated.

* [NaCl structures](automated/nacl-candidates.extxyz) and [metadata](automated/nacl-candidates.json) include four Cl–Cl contacts at 2.55 or 2.65 Å, two Na–Cl at 2.05 Å and two Na–Na at 1.92 Å from 109 eligible units. This focuses on the short Cl–Cl environment seen in the worst ordinary frame.
* [MgCl₂ structures](automated/mgcl2-candidates.extxyz) and [metadata](automated/mgcl2-candidates.json) include four matched pairs from 48 eligible pairs, balanced between low and high Mg coordination. Outer displacements preserve all positions within 4 Å of the central Mg.

These are targeted training candidates. The counts and distances are exploratory choices based on the diagnosis. Do not use these frames to claim independent accuracy or unbiased liquid properties.

## Reproduction

Use the [Hybrid V2 environment](curves/README.md), both local 256-frame archives, their verified Jacobians, the original sampled trajectories and plans, the historical timing and order records in ms8-refine-001, and the prior research files. Keep raw records under runs/hybrid_v2/auto-001. The CPU launcher submits one process per salt. Wait for each prerequisite to finish before launching its dependents. The controls, dynamics, acquisition and candidate jobs depend on search. The guarded replay depends on acquisition.

```bash
bash research/hybrid_v2/start_auto.sh auto_physics
bash research/hybrid_v2/start_auto.sh auto_search
bash research/hybrid_v2/start_auto.sh auto_control
bash research/hybrid_v2/start_auto.sh auto_dynamics
bash research/hybrid_v2/start_auto.sh auto_acquire
bash research/hybrid_v2/start_auto.sh auto_candidates
bash research/hybrid_v2/start_auto.sh auto_guard
python -m hybrid_v2.auto_report --static
python -m hybrid_v2.auto_export --static
python -m hybrid_v2.auto_report
python -m hybrid_v2.auto_export
python -m pytest -q research/hybrid_v2 research/molten_salt
```

The static report can run while dynamics are in progress. The full report requires both matched trajectories per salt. The [research evaluator](auto_export.py) checks file digests and returns eV and eV/Å on CPU. From the configured Python environment, call `reference("nacl", atoms)` or `reference("mgcl2", atoms)` imported from `hybrid_v2.auto_export`. The two parameter files are [NaCl](automated/nacl-fit.json) and [MgCl₂](automated/mgcl2-fit.json). Neither overwrites the earlier research fits.

## Dynamics and reciprocal-space accuracy

The selected fits each completed 2,000 steps at 1 fs from one training configuration, with velocities initialized at 1150 K and center-of-mass momentum removed. The CPU reference includes neighbor reconstruction and velocity Verlet. Timings exclude the distance audit and checkpoint writing. They do not measure GPU or LAMMPS throughput.

| Selected fit | Peak NVE excursion (meV/atom) | Minimum distance (Å) | Median CPU ms/step | Maximum cutoff derivative error (eV/Å) |
|---|---:|---:|---:|---:|
| NaCl | 0.02345 | 2.130 | 25.78 | 4.69 × 10⁻⁷ |
| MgCl₂ | 0.02822 | 1.973 | 251.35 | 6.75 × 10⁻⁷ |

Both passed the short stability limits of 2 meV/atom and 1.4 Å. [Selected trajectory summaries](automated/selected-dynamics.json) record the checks. The [collector](finish_auto.sh) verified and exported [both matched controls](automated/results.json). Median CPU times for the prior models were 27.06 ms/step for NaCl and 256.50 ms/step for MgCl₂. One trajectory per model gives no long-time stability or performance guarantee.

**A reciprocal-space caveat affects MgCl₂.** Training, cross-validation, acquisition and the trajectories above use the archived formal-charge PME grid. On eight new candidate geometries the maximum net-force norm reached 0.01427 eV/Å. Decomposition isolated the error to interpolation of the formal electrostatic field. The packaged CPU reference now replaces the formal reciprocal energy with direct Ewald before differentiation, preserving a conservative force. The real-space complement and induction model are unchanged. This reference is intended for small cells.

The [reciprocal audit](automated/reciprocal.json) found that direct Ewald changed individual force components by up to 0.001285 eV/Å relative to the archived mesh. Reducing the direct reciprocal wavelength parameter from 1.0 to 0.9 Å changed force components by at most 2.12 × 10⁻¹⁰ eV/Å. With the reference evaluator, net force norms were below 3.1 × 10⁻¹⁴ eV/Å, and rigid translation changed force components by less than 4.6 × 10⁻¹⁴ eV/Å. Reproduce with `python -m hybrid_v2.auto_ewald` after exporting the static package. These checks establish numerical consistency on eight geometries. Requalify the mesh or rebuild the Mg fits and repeat dynamics with a converged reciprocal treatment before deployment. The archived dynamics do not qualify the revised evaluator.
