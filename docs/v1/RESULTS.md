# Compact-MLFF 1.0.0rc5 · Evidence and limitations

For the current release see [rc15 results and limitations](RC15.md). The measurements below describe earlier experiments.

**Decision** — Keep the controller in offline development. The intervention policy showed no advantage over random selection on these pilots. Do not start new DFT jobs on the strength of this evidence.

[Repeat the classical replays](UNCERTAINTY.md) · [Try the portable workflow](PORTABLE.md) · [Proposed DFT-label experiments](DFT_SUPERVISION.md)

## What ran

1. **Prediction recording.** Each round saves training identities, group jackknife force spread, environment distance, candidate costs and predictions before inspecting acquired residuals.
2. **Calibration and evaluation.** Fit error estimates on out-of-fold predictions. Split out whole calibration groups for upper bounds. Report detection errors and abstain from interval claims when there are too few groups.
3. **Intervention.** Review suspect references and distinguish coverage, model capacity and calibration hypotheses. Use previous acquisitions to guide the next batch. A warning does not erase or replace a label.
4. **Generation and acquisition.** Screen unlabeled water and copper perturbations. Recompute information gain during selection and reserve random audit slots in the classical runs. Generated structures remain separate from the stored-data replay.
5. **Controlled revision.** Cross radial pair and angular network fits with the training data before and after each batch. Record regressions, bytes, latency and paired effects. The last comparison on seed 17 alone can export a model.
6. **Validation and packaging.** Compare seven policies, archive per-seed decisions, verify the evidence and confirm qualifying frozen models on separate classical samples. No live reference calls or GPU jobs were needed.

## Matched development comparisons

Values are final expanded pair model B worst-system Cartesian force RMSE in meV/Å, averaged over seeds 17, 41 and 73 except QE (17 only). Lower is better. All arms within each pilot matched call counts and estimated label debit. Counts include reserved labels. Timing depends on cached work and cannot establish a speedup.

| Policy | TIP3P water | EMT copper | Molecular PBE | Periodic QE |
|---|---:|---:|---:|---:|
| Random | 79.40 | 14.18 | 722.87 | 813.60 |
| Diversity | 76.86 | 14.12 | 722.87 | 816.41 |
| Adaptive | 77.25 | 14.26 | 722.87 | 828.13 |
| Width committee | 88.34 | 14.20 | 722.87 | 814.01 |
| Risk | 92.27 | 14.25 | 722.87 | 821.32 |
| Risk and diversity | 94.08 | 14.27 | 722.87 | 819.37 |
| Intervention | 90.07 | 14.27 | 722.87 | 819.37 |
| Stored calls per arm per seed | 39 | 39 | 8 | 14 |
| Cost units | 234 | 1248 | 39 | 2688 |

The molecular experiment exhausted all six acquisition candidates. Identical endpoints cannot distinguish the policies. Its two validation frames and the four periodic water validation frames in two groups are small development checks. Neither quantum pilot passed the declared export rule. Neither supported split-conformal intervals. No frozen historical confirmation labels were used.

The classical runs each used 19 calibration groups, six training anchors, two four-frame batches and six validation groups. Each seed also screened 32 new proposals without labels. The intervention arm covered 6/6 water groups in each seed, with mean upper bounds about 501, 552 and 499 meV/Å. Copper coverage was 6/6, 5/6 and 6/6 with bounds about 58, 70 and 71 meV/Å. These are force-vector diagnostics. Validation frames repeat across seeds. Broad bounds and few independent examples limit interpretation. Water failed at least one frame threshold on 6, 5 and 6 frames respectively. Copper had zero such failures for this policy, so its sensitivity to failures remains unknown. One copper committee run missed a failure. The sample is insufficient to approve autonomous selection.

## One-time confirmation

The controller could retain a pre-batch fit. Water retained A and copper selected B. Each used six new classical configurations outside the development loop. Thresholds were 5 meV/atom for energy RMSE, 100 meV/Å for force RMSE and 500 meV/Å for the largest absolute component. Both met these limits.

| Model | Energy RMSE | Force RMSE | Worst component |
|---|---:|---:|---:|
| TIP3P rigid dimers A | 2.82 | 30.92 | 187.40 |
| EMT periodic copper B | 3.65 | 15.31 | 55.26 |

These results apply only to the sampled classical geometries. They do not qualify liquid dynamics, material properties or DFT accuracy. Keep these confirmation sets sealed for subsequent development.

The classical inputs are reproducible with the example generator. The historical quantum inputs are outside the distribution. The two confirmation datasets remain separate from tuning.

## Portable workflow checks

The clean Python 3.11 installed-wheel suite passed 129 tests. A separate research checkout passed 404 tests with six warnings. Some of these tests use files outside the portable distribution. These suites overlap.

| Priority | Implemented path | Evidence and boundaries |
|---|---|---|
| Import | portable import and inspect | Hashed source and split manifests, ASE trajectories, ExtXYZ, PySCF JSON gradients, ASE QE output reader and LAMMPS metal proposals. Tests cover mappings, strain sign, units, quarantine, trajectory lineage and changed files. QE parsing relies on ASE and was not exercised with a live calculation. Convergence is an explicit attestation. |
| Preflight | portable preflight | CPU-only and two-device fixtures, missing engine and pseudopotential checks, plan and package inventory. An interrupted worker resumed after one persisted receipt. Exactly six receipts survived and the first was unchanged. Physical device contention was simulated using the actual file locks. |
| Lifecycle | portable promote and rollback | Verifies model and data binding, archives decisions, enforces regression allowances and atomically changes selection. Tests recover previous bundle contents byte-for-byte and detect tampering. Limited to matching portable stored studies with CPU bundles. |
| Applications | Review policy | Dimer and strain curves, component force and energy errors, close contact, energy drift and RDF checks. Tests include rejecting a strain regression despite lower force error. Short trajectories validate code only. |
| Extensions | portable adapters and evaluate | Four opt-in entry point types. Installed the separate fixture distribution locally and evaluated its trainer and net-force check with the wheel. |
| Applicability | portable predict | Element-specific descriptor distances, neighbor counts, size and chemistry guards. Both demos supported a validation geometry and abstained when required to provide unavailable prediction intervals. No statistical coverage claim. |

### Installed wheel demonstration

Each example used four pool frames and three separate validation frames with synthetic Morse labels. The two accepted development snapshots exercise different boundaries and electronic-state metadata. The synthetic calculator itself has no charge physics. Do not deploy these examples for scientific work.

| Example | Force RMSE (eV/Å) | Relative curve error (eV) |
|---|---:|---:|
| Mixed periodic cell | 0.002144 | 0.000225 |
| Charged isolated dimer | 0.000147 | 0.0000108 |

The bundled CPU fixtures exercise interfaces and failure handling. The installed reference engines and GPU performance require separate validation. The shipped estimators fit energy and forces.
