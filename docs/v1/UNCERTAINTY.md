# Should we acquire more labels or change the force field?

Use `study revise` to compare seven acquisition policies and two compact model families on **stored development labels**. It can also create an unlabeled shortlist for the next experiment. The replay makes zero live reference calls. It requires Linux, the installed CPU package and an extracted source tree for the examples.

## Run water and copper

From the source root, run the following in a fresh working directory tree.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python examples/revision.py runs/water-input --example water
compact-mlff study revise runs/water-input/study.yaml runs/water-revision \
  --seeds 17 41 73 --calibration-groups 19 --audit-slots 1 --attempts 32 --keep 4
compact-mlff study verify runs/water-revision
```

Open `runs/water-revision/report.html`. For copper, repeat the commands with copper in place of water. The [fixture generator](../../examples/revision.py) makes one frame per independent random stream, with 40 pool, six development validation and six separate confirmation groups. Water uses rigid TIP3P dimers. Copper uses perturbed periodic FCC cells with EMT. Labels are classical, precomputed examples. Each arm consumes up to 39 development labels including 19 calibration frames, six validation frames, six training anchors and two batches of four. A confirmation file stays outside the controller.

If the study returns DEVELOPMENT_MATCH, evaluate its frozen model once with the independent file.

```bash
compact-mlff study confirm runs/water-input/study.yaml runs/water-revision \
  runs/water-input/confirmation.extxyz runs/water-confirmation
compact-mlff study verify runs/water-confirmation
```

NO_MATCH withholds export. MET_LIMITS or MISSED_LIMITS refers to the specified confirmation sample and thresholds only. Do not use confirmation outcomes to revise this experiment. For a different model, plan a fresh confirmation source. No automatic publication, new labeling or GPU training occurs.

## Use your own stored labels

Prepare a [stored development policy](TUTORIAL.md#4-substitute-your-own-data) with the same element vocabulary for all structures. Keep entire source trajectories together and never substitute adjacent snapshots for independent groups. Declare target, domain and threshold choices before inspecting the outcomes. The replay fixes its model families and applies the supplied accuracy, cost, coverage, deployment caps and derivative checks. The ordinary study model list and architecture grid do not change these two estimators. Use study run for native models and adaptive fidelity. The replay runs its fixed rounds for comparison even if a target is met, stopping when funding or candidates run out. Compare debit and call counts before interpreting a ranking across systems of different sizes.

- **seeds** controls matched initial selections. The first seed is the sole export seed. Choose it in advance.
- **calibration-groups** sets aside whole pool sources using the configuration seed before drawing training anchors. Default zero. A large group costs one call per frame. Allow room for at least one acquisition after reserving these groups. This is separate from budget.calibration, which specifies training anchors per system.
- **audit-slots** reserves the first slots in each batch for uniform draws from affordable candidates. Default zero. Keep at least one policy choice. The resulting errors measure pre-acquisition prediction quality. These labels can enter training after scoring. Audit frames are not a permanent independent test set.
- **attempts** defaults to zero, disabling generation. With a positive count, set keep between one and attempts. Each seed produces at most keep unlabeled structures after the intervention replay. Validate their chemistry before applying any reference calculation.
- **resume** requires a matching input contract, code, plugin identity and environment. Repeat the original command with this flag only for an interrupted output. Use study verify on a completed run.

## How the six phases work

1. **Atom-level risk.** An eight-function radial pair model predicts energy and forces. A group jackknife with up to five blocks estimates per-atom force disagreement. Nearest training environments supply descriptor distances. The atom records include element, coordination and a local force-vector error estimate in meV/Å. Each frame includes its worst atom, neighbors, mean, maximum and 90th percentile of atom risk.
2. **Calibration.** With at least four training source groups, fit a smoothed local failure-frequency estimate from group-held-out predictions. A frame fails if its energy-per-atom error, Cartesian force RMSE or largest absolute force component exceeds its limit. Local force-vector magnitudes have a different scale. Fewer groups give an explicitly uncalibrated ranking heuristic. A separate 95% split-conformal upper bound uses the maximum normalized atom error within each reserved source. It abstains below 19 calibration groups. This is the minimum finite order statistic, not evidence of accuracy. Statistical interpretation requires exchangeable independent groups. Shifted chemistry, adaptive sampling or a different group size distribution can defeat coverage.
3. **Diagnosis.** Record measured residuals after freezing predictions. Large errors with poor support suggest data acquisition. Covered failures with small disagreement motivate an angular challenger. Isolated discrepancies or excess total force trigger a reference review. The net-force screen uses the configured force threshold as a heuristic for closed systems without external fields. It never modifies or discards a label. Transfer flags in the diagnosis API can request a paired audit. The stored replay has a single reference level.
4. **Selection and generation.** Compare random, diversity, adaptive feedback from training probes, disagreement across widths 6/8/12, risk alone, risk times marginal information per cost, and the intervention arm. The latter prioritizes less-used parents and revises the next acquisition using the last batch diagnosis. It favors neighborhoods near uncovered failures, prioritizes disagreement with a challenger for possible model bias and reduces reliance on risk after a calibration or reference warning. A configured acquisition plugin adds an eighth arm. Development validation labels do not guide the picks. Generation targets high-risk training atoms, rotates or translates intact water molecules, strains periodic cells or displaces local atoms. Reject contacts and duplicate geometries before shortlisting. These proposals are never assigned their parents' labels.
5. **Model and data comparison.** Each step compares radial pair and seeded angular network fits on the same two sets. A and C use training data before the batch. B and D include the batch. Compare A versus B for a data effect, A versus C for a model effect, then B versus D. Inspect per-system regressions. Final export considers only the last crossed experiment of the first seed's intervention arm. A qualifying earlier fit may win. The model identity and training IDs are locked. A reference warning can withhold the export.
6. **Evaluation.** Read precision, recall, low-risk misses, retained-fraction error rates, Brier score for fitted estimates and empirical group coverage. The summary compares final B models across policies, which may differ from the export. The bounds apply to the pair estimator, never automatically to an angular challenger. Fixed validation groups are reused across seeds. No performance superiority is implied. Verify the study before independent confirmation.

## Evidence layout

| File | What to inspect |
|---|---|
| protocol.json and SEED/roles.json | Source and input hashes, budgets, reserved groups and matching anchors |
| SEED/POLICY/ROUND/selection.json | Locked training digest, model identity, scores for every candidate, audit choices, costs and adaptation |
| outcome.json | Residuals on the acquired frames, reference flags, diagnosis and scoring time |
| validation.json and comparison.json | Frozen validation predictions, four variants, effect estimates, fit time, latency, size, resource and error gates |
| SEED/proposals.json and optional proposals.extxyz | Rejected and selected operations, parent identities, targeted atoms and zero label calls |
| revision.json and report.html | Aggregate decisions, costs and reliability. Timing is diagnostic because arms can reuse computations |
| model/ | Verified passport and potential when a model qualifies |

The Python equivalents are `compact_mlff.api.revise`, `verify_revision`, `confirm`, `RiskModel` and `reliability`. In the predictor API, supply only development frames and a mapping of IDs to energy in eV and forces in eV/Å. Call predict before revealing an evaluation label. Pass the saved prediction and label to observe. Keep the output for reliability analysis.
