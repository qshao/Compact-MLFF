# Diagnose failures and test candidate repairs

These are opt-in development workflows for [projects](PROJECTS.md) and [LAMMPS campaigns](CAMPAIGN.md). Rebuild both native libraries together. Use fresh output directories. Preserve earlier builds for replay. Keep frozen confirmation and final holdouts separate throughout.

## P109–P114 · Replay an incident without DFT

Run this on a completed campaign directory containing campaign.json, including one that stopped early.

```bash
compact-mlff study diagnose project-result/md replay
compact-mlff study verify replay
```

For a local force response, append `--library build/libcompactmlff.so` to the first command. Its hash must match the campaign. The diagnostic reads saved block endpoints. It cannot recover events between them. Review diagnosis.json and any precursor, terminal and proposal XYZ files before using them. Indices start at zero. Inspect proposed geometries for overlaps and duplicates before labeling. A proposal file does not contain reference labels.

Enable the same monitor during sampling by adding the following under the existing project campaign block, or at the top level of a standalone campaign.

```yaml
guard:
  mode: fixed
  bond_factor: 1.18
  stretch: 0.35
  angle_deg: 50
  gap_A: 0.2
  lookahead: 1
  stiffness: 200
  window: 3
```

The monitor infers an initial bond graph from covalent radii with minimum-image distances. It tracks changes in coordination, initial bond lengths and angles. The fixed mode scores relative stretch and angle change. For hydrogen near two N, O or F atoms it extrapolates their distance difference over one reporting interval. A closing gap can trigger early intervention. Reactive mode disables the fixed graph and sharing penalties. Disable fixed_water for reactive runs. Overlap and extreme local stiffness checks remain active. A central force difference at ±0.001 Å estimates one directional curvature in eV/Å² at the flagged site. This is a local probe. It cannot establish vibrational stability.

The maximum normalized signal is combined with existing coverage and disagreement checks. Thresholds are heuristics. Tune them on development data for the chemistry and reporting interval. Distance matrices scale quadratically. Use short blocks when investigating failures. For a 64-water development replay the first warning at step 50 involved a different hydrogen from the terminal event at step 600. The latter site crossed the forecast threshold at step 575. This retrospective example provides no calibrated lead time.

## P115–P120 · Repair and rollback

With no reference configured, an unsupported endpoint stops sampling and saves a shortlist. Physical alerts produce displacements along the flagged pair. The observed endpoint takes priority if eligible. Remaining variants are ranked by proxy score per estimated cost. Each candidate here has the same atom count and unit price. This heuristic makes no global cost optimality claim.

To permit acquisition configure the matching reference, max_labels and max_cost as described in [campaign controls](CAMPAIGN.md). A hard topology, drift or stability stop takes precedence. Guarded repair reuses the existing training labels and doubles the new point's loss weight. It tries retraining the output layer and the full network from the incumbent. The candidate must improve the acquired point, limit regression on previous training labels to 1%, pass tuning checks and clear a replay from the previous accepted state. Inspect repair.json, campaign.json and the retained model digest. A rollback consumes the label budget. A revised trajectory starts a new statistical segment.

## P121–P126 · Test composition, phase and state transfer

Create transfer.yaml using compatible [stored studies](PORTABLE.md). For a single-study smoke test follow the [CPU transfer example](TUTORIAL.md#6-screen-a-stored-dataset-for-transfer). Set polar to false for a base installation.

```yaml
studies:
  liquid:
    study: liquid/study.yaml
    phase: liquid
  solid:
    study: solid/study.yaml
    phase: crystal
polar: true
```

```bash
compact-mlff study transfer transfer.yaml screen
compact-mlff study verify screen
```

Use unique source groups across independent studies, at least four pool groups per study and separate development validation. Match method ID, energy convention, cutoff, boundary conditions and error limits. Verify the reference conventions yourself. Set charge and spin (2S) in each study's chemistry block and total_charge_e and spin on its frames. Open shells and ions require isolated geometries. The molecular, ionic, metallic and extended categories are structural hints only.

The ASE calculator in compact_mlff.science.transfer fits element offsets and conservative pair terms with charge and spin channels. The optional polar arm needs PyTorch. It adds a fixed environment-dependent electronegativity correction and differentiates the constrained charge solve. Selection uses tuning groups before validation. The saved model.json is for the Transfer calculator. It has no native LAMMPS export. The leave-one-phase and empirical-formula checks refit a fixed local baseline on the remaining pool groups. An empty axis means only one class was supplied. UNSUPPORTED means training coverage was missing. Ratios above one miss the specified limits. These screens cannot qualify a new chemistry.

## P127–P132 · Compare deployment choices

Merge these settings into a neural project. Keep the shared history file outside the output directory.

```yaml
history: neural-history.sqlite
search:
  efficiency: true
  candidates: 6
  objective: utility
  compression_tolerance: 0.005
```

At least four slots are required. Three architecture families and a shorter residual cutoff are prioritized. The physical prior keeps its own cutoff. History can reorder additional slots using compatible hardware, method, timing mode, chemistry and architecture records. It cannot qualify an arm. Keep separate histories for independent evaluations. Finalists record median cold neighbor, input and force-evaluation times under timing.torch_stages. Actual selection uses the measured p95 latency, including LAMMPS when configured. The utility objective minimizes worst-seed tuning ratio times the square root of latency in milliseconds times serialized KiB among eligible Pareto candidates. Size is a deployment cost proxy. All arms share the labeling budget.

Structured pruning removes the lowest output-weight quarter of hidden channels, including both inputs of message updates. Compare the first exported seed's maximum tuning force change in eV/Å against compression_tolerance. Every seed contributes to the accuracy gate. Widths 8 and 16 have specialized CUDA kernels and other widths retain the generic path. Measure performance on the target device.

For nonresident LAMMPS add `skin: auto` under campaign to compare 0.5, 0.3 and 0.8 Å neighbor skins. Each probe uses ten warmup steps and three timed blocks of twenty. A replacement needs matching positions and velocities and over 3% higher median throughput. The selected skin is fixed for that campaign. Resident CUDA uses its own neighbor implementation. No speedup is guaranteed.
