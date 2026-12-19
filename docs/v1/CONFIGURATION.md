# Study configuration reference

Start with `compact-mlff study init demo` or `compact-mlff study init adaptive --example adaptive`. The YAML is the complete input. The offline editor produces equivalent JSON. Validate edits with `compact-mlff study plan demo/study.yaml` before starting a study. For a geometry-only job use the separate schema at the end.

## Which file should I edit?

| Command | Configuration | Where the rc15 controls go |
|---|---|---|
| `study run` or `study plan` | Study YAML described below | Data, methods, accuracy, budgets and study models |
| `run project.yaml` | [Project recipe](PROJECTS.md) referencing a study | Top-level history path, search.efficiency, search.objective, campaign.guard and campaign.skin |
| `study auto` | [Neural policy](AUTO.md) passed with --policy | Top-level efficiency, candidates and objective. Pass --database separately |
| `study campaign` | [Campaign recipe](CAMPAIGN.md) | Top-level guard and skin, with a frozen auto directory or inline search |
| `study diagnose` | Existing campaign directory | Uses the recorded guard or defaults. Supply the matching --library for force response |
| `study transfer` | [Transfer YAML](TUTORIAL.md#6-screen-a-stored-dataset-for-transfer) | Named studies with study and phase fields, plus optional polar |

The offline study editor covers the study schema. Use separate files for the other commands. Paths in project and transfer recipes resolve relative to the recipe file.

## Required fields

| Field | Meaning and constraints |
|---|---|
| scope | `development` for scientific inputs or `SYNTHETIC_TEST_ONLY` for the built-in Morse engine |
| seed | Positive integer. Keep fixed when comparing policies |
| cutoff | Positive descriptor radius in Å. Also the default model cutoff |
| radius | Positive distance in descriptor space used for coverage. This is dimensionless |
| systems | Named mappings with `pool`, `valid` ExtXYZ paths relative to the config, and positive `weight` for acquisition |
| methods | Named reference recipes with engine, cost and engine-specific fields below |
| target | Exact name of the method used for validation |
| models | Named candidate specifications. Search can populate this mapping automatically |
| accuracy | Four positive values described below |
| budget | Initial comparisons, additional rounds, batch size, call limit and stopping rule |

Names begin with a letter. Use letters, digits, underscore and hyphen, up to 63 characters. Duplicate keys are rejected. Use ordinary decimal numbers or YAML scientific notation like `1.0e-6`. A study uses fully periodic cells or isolated structures. Keep distinct sources in separate roles and supply a nonempty group_id on each frame. See [the working stored-label policy](TUTORIAL.md#4-substitute-your-own-data).

## Labels and chemistry

Each method declares a positive `cost` and optional `size_exponent` in (0, 4], default 1. The debit for one structure equals cost times atom count raised to that exponent. Use measured relative prices for your system. It is an estimate, not wall time.

| engine | Additional fields |
|---|---|
| stored | Supply a string `id` matching each frame's method. Use exactly one level, with energy in eV and forces in eV/Å. New sampling and generation need live labels |
| morse | `settings` accepts ASE Morse parameters such as epsilon, rho0 and r0. Every method must be synthetic |
| pyscf, xtb | Supply molecular `settings` including charge and spin from the [engine template](../../configs/gpu_engines.example.yaml) |
| qe | Supply periodic plane-wave `settings` from the same template. Use a consistent PBE pseudopotential set |

LAMMPS uses the standalone reference command. It is outside the study methods list.

Optional `chemistry` accepts integer `charge` and nonnegative integer `spin` (2S), both default zero. For charged or open-shell molecules supply matching total_charge_e and spin on the frames and explicit pool geometries. Use `variable_composition: true` for different stoichiometries with network models and a single method or adaptive correction. Calibration must span the compositions.

## Accuracy and budgets

```yaml
accuracy:
  energy_meV_atom: 5
  force_meV_A: 100
  worst_meV_A: 500
  method_fraction: 0.25
budget:
  calibration: 4
  rounds: 2
  batch: 2
  max_calls: 12
  stop_when_met: false
```

The first three limits apply per system to energy RMSE per atom, Cartesian force RMSE and the largest absolute force component. The method fraction (0, 1] scales the allowances used to check cheaper labels. Positive integer calibration is per system and at least two. Reserve calibration × systems × methods plus all validation frames before allocating any additional labels. A paired audit consumes two calls. Rounds and batch are positive upper bounds. Set stop_when_met to true for early termination on a qualifying fit.

Optional `convergence` accepts positive `max_cost`, `coverage` up to 1, integer `patience` and `min_gain_per_cost` with patience. Coverage is a per-system export floor. Patience counts consecutive rounds with insufficient improvement in best normalized error per added cost.

## Model choices and search

- `{family: pair, width: 8}` uses radial regression. Width is 2–256.
- `{family: network, width: 24, depth: 2, radial: 8, angular: false}` uses seeded features. Width is 2–256, depth 1–5, radial 2–64. Optional ridge defaults to 0.0001. Optional cutoff overrides the study cutoff.
- Native families `mace`, `mace_les`, `nep` and `qnep` require width and positive integer steps. NEP generations are multiples of 50. Use periodic water with cutoff at least 4 Å, cell lengths greater than twice the cutoff and separately installed [GPU backends](GPU.md).

Optional `search` adds candidates to the explicit models. Reserve auto-prefixed names for the generator.

```yaml
search:
  objective: bytes
  trials: 5
  widths: [8, 16, 32]
  depths: [1, 2]
  angular: [false, true]
  radial: [4, 8]
  cutoffs: [4.0, 5.0]
  md_steps: 4
  dt_fs: 0.1
  drift_meV_atom: 1.0
```

Choose bytes or latency and a positive number of trials. Each list can contain up to 64 distinct values. Limit the Cartesian grid to 100,000 combinations. Optional `native` maps native families to steps. Set `max_bytes`, `max_ms` or portable-only `max_workspace_bytes` for resource gates. Workspace measures traced allocations. The short zero-momentum MD diagnostic tests maximum energy deviation with a displacement guard. It cannot establish long-term stability.

## Optional adaptation

- **fidelity** requires exactly two methods. Set low to the cheaper method name, audit_every to a positive integer, radius to a positive descriptor distance, and optionally width (2–256, default 12). One calibration frame per system checks correction transfer. Outlying frames use the target. Periodic audits check both levels.
- **sampling** uses the fitted potential. Supply temperature_K as a mapping for every system, dt_fs, integer stride, integer frames and max_displacement_A. All values must be positive. Sample only in a supported neutral, closed-shell domain.
- **plugins** maps generation, acquisition, reference or model to a name and optional options mapping. See the [scoring interface](PLUGINS.md). Reference ranking is for static calibration only.

## Geometry generation

Use `compact-mlff study init seeds --example geometry` for a complete standalone file. Its top-level fields are systems, seed, radius, cutoff, rounds, generation and optionally plugins. Each system supplies pool, weight and optionally a separate probe file with role probe. A full study uses its development validation structures as adaptive probes.

| generation field | Use |
|---|---|
| attempts, keep | Positive integers per round with keep at most attempts |
| blocks | Map every system to a repeating list of contiguous molecular atom counts. For ordered whole waters use [3] |
| operations | Subset of pack, cluster, rotate, translate, compress, coordinate, distort, strain, interface, stretch, bend and torsion |
| modes | Unique choices among explore, exploit and stress |
| sizes | Positive molecule counts for packing and cluster extraction. Both require matching ordered molecules |
| spacing_A, gap_A | Defaults 3.3 and 10.0 Å |
| min_contact_A, contacts_A | Default minimum 1.0 Å plus optional element pair limits such as O-O. Inspect unusually close contacts before labeling |
| adaptive, balance | Booleans defaulting to false and true. Adaptive standalone runs require separate probe groups |
| size_exponent | Standalone cost exponent, default 1. In a full study set it under methods |

Standalone generation screens geometries only. Use `compact-mlff study generate seeds/generation.yaml proposals` followed by `compact-mlff study verify proposals`.
