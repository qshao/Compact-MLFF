# One-command development projects

The project runner connects stored development studies, coverage assessment, optional neural selection, LAMMPS sampling and offline review. It runs on one Linux workstation. Keep confirmation and frozen final data outside the project. The software never grants application acceptance.

For the rc15 options see [monitoring, repair and transfer](REPAIR.md). The minimal project below stops after fitting a baseline. Only projects that reach a configured campaign produce an md directory for replay.

## Try a small example

Install from the source tree. The example uses synthetic Morse labels for a periodic NaCl cell. Start from a fresh directory for each import.

```bash
python -m pip install .
python examples/portable.py examples/demo-solid solid
compact-mlff portable import examples/demo-solid/recipe.json examples/demo-solid/data
compact-mlff run examples/project.yaml --preflight
compact-mlff run examples/project.yaml
compact-mlff study verify examples/project-result
```

Open `examples/project-result/index.html` locally. Filter the records, inspect the cluster populations and, for neural projects, toggle eligible finalists. The page is regenerated at stage boundaries. Reload to see changes. `REPORT.md` summarizes decisions and recommended actions. The default path fits a radial baseline with no PyTorch or LAMMPS dependency. A result of BASELINE_SCREEN is a preliminary error check.

`python examples/qualify_release.py` tests the installed CLI in a temporary directory. It exercises import, preflight, fitting, resume, verification and rejection of a damaged model copy. No GPU or external data are required. The release workflow runs this on the installed wheel.

## Configure a neural project

Install the neural extra with `python -m pip install '.[neural]'`. Follow the [stored data guide](PORTABLE.md) and [LAMMPS build instructions](ADVANCED.md). Rebuild both native libraries together for rc15. Run `compact-mlff run project.yaml --preflight` to inspect missing prerequisites and local tool paths. This checks paths and records binary hashes. A working shared MPI ABI and a usable device still require an execution test.

The following example assumes a stored periodic water study with one composition, at least four pool groups and disjoint validation groups. Paths resolve relative to the project YAML. Provide conservative thresholds appropriate to your system.

```yaml
study: water/study.yaml
output: runs/water
history: runs/trials.sqlite
coverage:
  clusters: 8
  steps: 3
  displacement_A: 0.025
  tolerance: 0.0
search:
  epochs: [2, 5, 12]
  seeds: [17, 41]
  candidates: 6
  efficiency: true
  objective: utility
  physical_penalty: 0.1
  retries: 1
  race:
    lmp: build/lmp/lmp
    plugin: build/pair/compactplugin.so
    steps: 50
    drift_meV_atom: 1.0
campaign:
  lmp: build/lmp/lmp
  plugin: build/pair/compactplugin.so
  start: first
  radius: 0.8
  spread_meV_A: 300
  segments: 100
  steps: 50
  dt_fs: 0.25
  temperature_K: 300
  ensemble: NVE
  cumulative_drift_meV_atom: 2
  fixed_water: true
  guard: {}
burn_in: 10
precision:
  temperature_K: 5
  pressure_bar: 500
  coordination: 0.1
```

Run `compact-mlff run project.yaml`. CPU runs stay in the foreground. For GPU 1 set top-level `gpu: 1` and install a matching CUDA build. The CLI submits a logged systemd user service. Optional campaign fields `resident: true` and `graph: auto` enable resident integration and graph tuning. Keep one intensive job per GPU. Use `compact-mlff run project.yaml --resume` after interruption with unchanged source, settings, binaries and inputs. A completed project is verified on resume. Incomplete segments replay from the previous committed restart. Never resubmit an unverified live reference call without reconciling its cost.

The example opts into pruning and physical monitoring. Its thresholds are illustrative. With no reference configured, an unsupported geometry ends sampling and preserves proposals. If MD blocks were written, run `compact-mlff study diagnose runs/water/md runs/water-replay` from the recipe directory. Keep replay output outside the verified project. A separate [transfer screen](REPAIR.md) consumes stored studies directly.

The race and campaign blocks are optional. A campaign requires a neural search and an eligible winner. Use the existing [campaign controls](CAMPAIGN.md) for reference budgets and revision. Stored mode alone issues no DFT calls. The runner does not install software, download models or choose a DFT method on your behalf.

## Interpret the evidence

| Phases | Evidence and limits |
|---|---|
| P85–P87 | Training-only farthest-first centers cover element-resolved radial and directional descriptors. Unused pool atoms beyond the study radius are counted as gaps. Finite-difference ascent moves an atom from a sparsely populated cluster after contact checks. A distinct successful geometry is saved as an unlabeled proposal. |
| P88–P90 | Inverse square-root cluster frequencies determine bounded training weights. Leave-group-out force outliers and net force imbalance prompt review. Preserve flagged frames, center frames and lineage representatives. Removal requires every tuning metric of a fixed radial proxy to remain within the declared relative tolerance of the full fit. Check the final neural model separately. |
| P91–P94 | The [neural search](AUTO.md) adds optional matched LAMMPS timing and a drift objective. Finalists run ten warmup steps and three timed blocks on one training geometry. The p95 is computed over block-average step costs. The teacher committee screens by spread and distance. Pseudo-label weight tapers toward zero and rare-environment weighting increases during training. The conservative energy residual supports a soft penalty for force magnitudes above the reference plus the force scale. |
| P95–P96 | Optional calibration field `contact_A` increases the local uncertainty scale with smooth contact counts before group calibration. Independent calibration groups are still required. Numerical training failures retry from the most recent checkpoint or initialization with a fourfold learning rate reduction per retry. Other failures propagate. |
| P97–P100 | `Polar(spec, device="cuda")` runs the differentiable charge solve and tensor arithmetic on CUDA with CPU ASE neighbor construction. The polar calculator remains separate from LAMMPS. The plugin supports periodic message passing on one rank via the global graph. Resident blocks reuse neighbor and force buffers and fuse clearing with the first velocity update. Graph tuning requires matched endpoints and a median advantage above 3%. |
| P101–P102 | Cumulative NVE drift resets on model revision. Fixed-water monitoring checks molecular assignment at every endpoint. A topology error preserves the rejected frame and stops the campaign. Statistics discard earlier model versions and burn-in. They estimate correlation time, split the remaining samples into blocks, require eight or more blocks, and compare a 95% Student interval and half-series shift to the requested precision. These are diagnostic intervals, sensitive to stationarity and sample size. |
| P103–P108 | A single YAML, dependency scan, local dashboard, installed extensions, Markdown report and automated release fixture share the same checked records. |

For NVT or NPT omit the cumulative drift field. A pressure precision target is a half-width in bar. Available built-ins are temperature_K, pressure_bar, volume_A3, density_g_ml, coordination and donated_bonds. Precision measures sampling uncertainty. Agreement with independent reference data requires a separate qualification. Do not use fixed-water monitoring for intentionally reactive systems.

A development match can still lead to STOP_TOPOLOGY, STOP_STABILITY, STOP_DRIFT or MORE_SAMPLING. Inspect `md/round-*/decision.json`, `statistics.json` and the retained endpoint before further labeling. A geometry flag alone cannot prove an erroneous reference calculation.

## Installed extensions

Only enable trusted packages. Extensions run as Python code with the user's privileges. The distribution, version and target are recorded. Duplicate entry points fail preflight. A backend factory receives the retained training frames and an options dictionary and returns an ASE calculator. It is evaluated on tuning frames as a comparison, outside automatic deployment selection. An observable receives an ASE snapshot copy and options and returns one finite scalar.

```toml
[project.entry-points."compact_mlff.v1.backend"]
local_fit = "my_package:fit"

[project.entry-points."compact_mlff.v1.observable"]
box_length = "my_package:length"
```

```yaml
backends:
  local_fit: {}
observables:
  box_length:
    half_width: 0.01
    options: {}
```

For example, `def length(atoms, options): return float(atoms.cell.lengths()[0])`. Observable plugins require a campaign. Use physically meaningful fluctuations and a variable cell when evaluating a box-length uncertainty.
