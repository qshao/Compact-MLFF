# Automatic neural training

Use this workflow to find a small energy-conserving model for one composition on a specified device. A search can return NO_MATCH. It consumes stored development labels and makes no new electronic structure calls.

## First run

From the source distribution use Python 3.11 or later in a fresh environment. If you need CUDA, provision a compatible PyTorch build first.

```bash
python -m pip install '.[neural]'
python examples/portable.py runs/solid solid
compact-mlff portable import runs/solid/recipe.json runs/solid/data
compact-mlff study auto runs/solid/data/study.yaml runs/search --database runs/history.sqlite
compact-mlff study verify runs/search
compact-mlff study retime runs/solid/data/study.yaml runs/search runs/cpu-times
```

This synthetic example checks the workflow. For real training use [the import guide](PORTABLE.md) and a stored development target with complete energies and forces, at least four independent pool groups and separate validation groups. Group related frames by trajectory or parent before import. Include complete compatible stress or molecular dipole labels if available. Exclude frozen final data. Use a plain study without plugins, custom search, generation, sampling or fidelity policies. Only max_cost is supported under convergence. The neural policy goes in a separate JSON file.

For a prepared periodic water study on a [configured Linux GPU host](GPU.md) with a persistent systemd user manager, run

```bash
compact-mlff study auto water/study.yaml runs/water --policy configs/auto_water64.json --gpu 1
compact-mlff study status runs/water
```

The GPU command submits a service with a sibling log. Assign only one intensive job per physical GPU. Use the same command with --resume after interruption. Preserve inputs, policy, software, device and checkpoint files. Service survival across logout requires a persistent user manager. The CLI retime command runs on CPU. For GPU timing use api.retime with gpu set to the leased physical device in a persistent job with that device visible.

## How selection works

| Stage | Behavior |
|---|---|
| P18–P28 | Reuse the stored-data budget, reference audit, geometry proposals, group checks, physics probes, MD and portable application checks. The uncertainty revision and grouped science studies remain separate controls. |
| P29–P30 | Split whole pool groups for tuning using the first seed. Characterize the remaining training set by descriptor rank, elements, force distribution and energy spread. Fit a radial energy prior on training data only. |
| P31 | Screen the selected grid by trainable parameter count. Continue promising fits through cumulative epoch budgets with successive halving. Retain a distinct family when available. |
| P32 | Introduce harder force examples progressively. Scale energy, forces and available periodic stress losses with bounded adaptive weights. Use AdamW, gradient clipping and checkpoints. Molecular dipoles inform a fixed charge model. |
| P33–P34 | Measure synchronized changed-coordinate predictions and short ASE dynamics. Reject finalists exceeding the worst seeded tuning error, latency, memory or file limits. Compute the Pareto set over normalized error, P95 latency, serialized bytes and incremental GPU memory. |
| P35–P36 | Train matching small students with and without separately marked teacher labels. Require training ancestry, bounded force disagreement and descriptor distance. Skip distillation if none qualify. Test FP32 conversion against a force deviation limit. |
| P37 | Compare radial, angular and message-passing networks. Differentiate the total scalar energy for forces and periodic stress. A smooth core term can be enabled per candidate. |
| P38 | Store finalist summaries in an optional external SQLite file. Similar studies on matching hardware and elements can influence trial order. This is a nearest-neighbor heuristic. Every new fit must pass its own gates. |
| P39 | Freeze one first-seed payload before evaluating validation groups. Require reference, physics, dynamics, scaling and configured application checks. Failure withholds the bundle. Independent confirmation is a separate decision. |

The default policy uses seeds 17 and 41, six candidates, cumulative epochs 2, 5 and 12, and the fastest eligible model. Set objective to accurate, smallest, memory or balanced to change the rule. Balanced minimizes the product of the worst normalized error and P95. The accuracy ratio is the largest per-system error divided by its corresponding limit. Each seed must be at or below one. Speed and compression deviation are measured on the first seed. CPU GPU-memory values are zero. GPU allocation measures model tensors and incremental PyTorch workspace, excluding resident process overhead.

To add a candidate use a grid entry such as `{"grid":{"small_angle":{"width":12,"depth":1,"lr":0.003}}}`. Unspecified fields inherit angular-16. Increase candidates to include the desired entries and inspect protocol.json for the actual shortlist. Use max_parameters for initial screening, max_bytes for the serialized model, max_gpu_bytes for device tensors and max_ms for P95. Optional native_teachers names configured GPU study models from NEP, qNEP, MACE or MACE-LES. These require the separate backend environments and participate as teachers after tuning checks. The automatic architecture grid covers the built-in residual networks.

Inspect finalists.json, distillation.json, validation.json, scaling.json and auto.json. Compare timing blocks before drawing speed conclusions. Retiming leaves selection unchanged. See [the water pilot](AUTO_WATER64.md).

## Optional efficiency search

Save the following as efficiency.json for a standalone search. In a project, place the same fields under search and put history beside search.

```json
{"efficiency": true, "candidates": 6, "objective": "utility", "compression_tolerance": 0.005}
```

```bash
compact-mlff study auto runs/solid/data/study.yaml runs/efficient --policy efficiency.json --database runs/efficient.sqlite
compact-mlff study verify runs/efficient
```

Efficiency mode requires at least four candidates. It adds a shorter residual cutoff, per-stage PyTorch timings and a pruned finalist. The utility objective requires efficiency mode. It combines the worst seeded error ratio, p95 latency and serialized model size. Compare the eligible alternatives and their rejection reasons in finalists.json. The [efficiency guide](REPAIR.md) explains the exact score and the limits of timing comparisons.

## Independent checks and deployment

Predeclare application checks and a qualification policy before launching a new search. Illustrative settings follow. Determine appropriate limits for the intended use.

```json
{
  "md":{"steps":40000,"dt_fs":0.25,"checks":{"force_rmse":{"limit":0.1}}},
  "qualification":{"min_groups":3,"min_md_fs":10000,"require_checks":["force_rmse"]}
}
```

Use separately obtained confirmation data for every system with role confirmation, a new group_id and matching reference identity. Ensure scientific independence yourself. The example application check runs on development validation. Independent confirmation checks energies and forces.

```bash
compact-mlff study confirm water/study.yaml runs/water independent.extxyz runs/confirmation
compact-mlff study qualify runs/water runs/confirmation runs/decision
```

The shipped pilot policy omits qualification and therefore withholds deployment. A successful decision copies a verified bundle and records PASSED_DECLARED_CHECKS. It cannot certify an application. Establish appropriate long-time stability, properties, domain coverage and error tolerances separately. Treat local manifests, checkpoints and bundles as trusted inputs. Keep independent data outside all training and search histories.
