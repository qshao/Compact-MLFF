# Compact-MLFF

[![CPU studies](https://github.com/qshao/Compact-MLFF/actions/workflows/ci.yml/badge.svg)](https://github.com/qshao/Compact-MLFF/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-24705a)](LICENSE)

**Design a compact machine-learned force field within a labeling budget.** Start with structures from classical MD, a trained potential or a geometry generator. Request reference energies and forces for selected structures, compare small models and see which ones meet your limits.

[First study](#first-study) · [Water research](#periodic-water-research) · [Molten salts](#molten-salt-research) · [Examples](#choose-an-example) · [Configuration](docs/v1/CONFIGURATION.md) · [Python API](docs/v1/API.md) · [GPU setup](docs/v1/GPU.md) · [FAQ](docs/v1/FAQ.md)

## Compact-MLFF 1.0.0rc15

Start with the [CPU study](#first-study) to check your installation. For a connected workflow, the [project runner](docs/v1/PROJECTS.md) connects coverage analysis, optional neural training and monitored LAMMPS sampling in one YAML file.

| I want to… | Start here |
|---|---|
| Prepare development data | [Import trajectories](docs/v1/PORTABLE.md) · [Choose DFT labels](docs/v1/DFT_SUPERVISION.md) |
| Decide what to label next | [Uncertainty and acquisition](docs/v1/UNCERTAINTY.md) · [Grouped comparisons](docs/v1/SCIENCE.md) |
| Find a compact model | [Neural search](docs/v1/AUTO.md) · [CompactOps](docs/v1/COMPACTOPS.md) · [Pruning and latency tradeoffs](docs/v1/REPAIR.md) |
| Run molecular dynamics | [LAMMPS campaigns](docs/v1/CAMPAIGN.md) · [Single GPU](docs/v1/SINGLE_GPU.md) · [Ensembles and polar models](docs/v1/ADVANCED.md) |
| Investigate instability | [Replay a failure, test a repair and check rollback](docs/v1/REPAIR.md) |
| Assess transfer across chemistry | [CPU transfer example](docs/v1/TUTORIAL.md#6-screen-a-stored-dataset-for-transfer) |
| Deploy and benchmark | [C++ and CUDA runtime](docs/v1/RUNTIME.md) · [Accelerators](docs/v1/ACCELERATORS.md) |
| Interpret the evidence | [rc15 results and limits](docs/v1/RC15.md) · [Earlier results](docs/v1/RESULTS.md) |

## Four research questions

1. **Which systems need more coverage?** Compare local atomic environments across systems and identify gaps in development data.
2. **Which structures should receive labels?** Screen geometric perturbations, including compressed contacts, then rank candidates by information gain, novelty and estimated cost.
3. **Which reference level is adequate?** Calibrate cheaper methods against a target and check whether the correction transfers.
4. **How small can the model be?** Compare architectures against accuracy, memory and runtime criteria. Test the frozen selection on independent data.

```mermaid
flowchart LR
  A[Structures] --> B[Screen and select]
  B --> C[Acquire labels]
  C --> D[Fit compact models]
  D --> E{Check development limits}
  E -->|More budget| B
  E -->|Eligible| F[Freeze and confirm]
  E -->|No eligible model| G[Report NO_MATCH]
```

## First study

Use the extracted rc15 source directory for this version and skip the first two commands below. Cloning instead follows the repository’s default branch. Check the installed version before reproducing a result. The CPU workflow runs on Linux. CI covers Python 3.11, 3.12 and 3.13. It needs no GPU, downloaded model or electronic structure package. Use a fresh directory and an internet connection for installation.

```bash
git clone https://github.com/qshao/Compact-MLFF.git
cd Compact-MLFF
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m pip check
compact-mlff --version
compact-mlff study init demo
compact-mlff study plan demo/study.yaml
compact-mlff study run demo/study.yaml result
compact-mlff study verify result
```

Expect `SYNTHETIC_MATCH` and a verified result. Open **result/report.html** in a browser. The demo uses analytic Morse labels. Inspect the selected model in `result/model/passport.json`. A study that returns `NO_MATCH` retains its evidence and withholds the model.

To test your installation from the repository root, run the following commands.

```bash
python -m pip install '.[test]'
python -m pytest -q
```

## Choose an example

| Goal | Command in the activated environment |
|---|---|
| Fit rigid water dimers with ASE TIP3P labels | `python examples/materials.py water runs/water` |
| Fit periodic copper with ASE EMT labels | `python examples/materials.py copper runs/copper` |
| Generate structures without reference calculations | `compact-mlff study init seeds --example geometry` |
| Try adaptive reference correction and model search | `compact-mlff study init adaptive --example adaptive` |
| Explore varying compositions | `compact-mlff study init mixed --example mixture` |
| Install a ranking algorithm | `python -m pip install ./examples/novelty` |

The [materials walkthrough](docs/v1/MATERIALS.md) explains both classical datasets. The [tutorial](docs/v1/TUTORIAL.md) continues each starter through fitting and verification and shows how to supply your own DFT data. Run the [first study notebook](examples/first_study.ipynb) or the [materials notebook](examples/materials.ipynb) interactively with `python -m pip install jupyterlab` followed by `jupyter lab`.

## Bring your own data

Try a small, synthetic periodic example before importing your own development trajectories. These commands run locally on a CPU and make no DFT calls.

```bash
python examples/portable.py runs/solid solid
compact-mlff portable import runs/solid/recipe.json runs/solid/data
compact-mlff portable preflight runs/solid/data
compact-mlff study run runs/solid/data/study.yaml runs/solid/run
compact-mlff study verify runs/solid/run
compact-mlff portable promote runs/solid/registry runs/solid/run runs/solid/data runs/solid/policy.json
```

Check `ready` before fitting and `accepted` before using the registry. The [portable workflow](docs/v1/PORTABLE.md) covers source formats, quarantined records, application checks, guarded prediction and rollback. The registry selects development models. Independent confirmation is a separate step.

### Test a model across independent trajectory groups

For a separate synthetic campaign with the imported solid above, run the following commands.

```bash
compact-mlff study science runs/solid/data/study.yaml runs/science
compact-mlff study verify runs/science
```

The [scientific campaign guide](docs/v1/SCIENCE.md) covers grouped comparisons, optional stress and dipole supervision, numerical checks, learning curves, label-free proposals and the [64-water policy](configs/science_water64.json). A development match still needs independent confirmation.

## Should you add data or change the model?

[Run the uncertainty tutorial](docs/v1/UNCERTAINTY.md) to compare seven acquisition policies, diagnose missed errors and test a larger angular model on matching training sets. The replay uses stored labels. It can generate additional geometries without calling DFT.

```bash
python examples/revision.py runs/revision-input --example water
compact-mlff study revise runs/revision-input/study.yaml runs/revision \
  --seeds 17 41 73 --calibration-groups 19 --audit-slots 1 --attempts 32
compact-mlff study verify runs/revision
```

## Inspect the decisions

The adaptive example creates an offline settings editor. Download the edited JSON beside the original YAML so relative data paths still work. The report records the selected method, iterations, costs and candidate checks.

| Local settings editor | Completed synthetic study |
|---|---|
| [![Editor showing accuracy limits and budgets](docs/v1/images/configure.png)](docs/v1/images/configure.png) | [![Study report showing the selected model and checks](docs/v1/images/report.png)](docs/v1/images/report.png) |

## Scientific scope

Version **1.0.0rc15** is a research preview. In a 64-water development replay, the guard stopped at step 50. A separate transfer model exceeded the validation limit by a factor of 1.73. See the [rc15 evidence](docs/v1/RC15.md). No qualified potential is distributed. In an earlier water study a development winner missed the independent dimer force threshold. The small periodic replay showed no advantage for adaptive acquisition. See the [results and limitations](docs/v1/MANUSCRIPT.md) before interpreting a match.

- [Architecture](docs/v1/ARCHITECTURE.md), [plugin guide](docs/v1/PLUGINS.md) and [contributing](CONTRIBUTING.md)
- [Engineering review](docs/v1/REVIEW.md), [third-party notices](THIRD_PARTY.md) and [citation metadata](CITATION.cff)
- [Releases](https://github.com/qshao/Compact-MLFF/releases) and [issue tracker](https://github.com/qshao/Compact-MLFF/issues)

For a downloaded wheel use `python -m pip install ./compact_mlff-1.0.0rc15-py3-none-any.whl`. The full source ZIP includes notebooks, tests and examples. GPU reference engines and native training packages require separate setup.

## Periodic water research

The [research source tree](research/latent_water/README.md) includes a 48,213-parameter hybrid water model, CUDA kernels, training experiments and a shared LAMMPS callback. The hybrid learns local geometry, blends four energy experts and uses particle-mesh Ewald for latent charges and dispersion. It accepts neutral periodic H/O water. It has no validated ionic-liquid or external-field response.

| Development measurement | Hybrid | MACE | MACE + cuEquivariance |
|---|---:|---:|---:|
| Full MD, 64 waters (ms/step) | 4.85 | 18.19 | 12.25 |
| Full MD, 1,024 waters (ms/step) | 45.13 | 272.11 | 176.30 |
| Validation force RMSE (eV/Å) | 0.0765 | 0.0547 | 0.0547 |

The [full LAMMPS benchmark](research/latent_water/MATCHED_MD.md) used 2,000 timed FP64 steps per case on one RTX A6000 with each model's own cutoff. These tiled liquid boxes test throughput over 0.5 ps. Accuracy is reported separately on [64-water development frames](research/latent_water/HYBRID.md). The short runs do not establish production stability.

* [Install and test the optional model](docs/v1/LATENT_WATER.md) or [inspect timings without a GPU or training data](research/latent_water/README.md#public-checkout).
* Read the [training record](research/latent_water/DATA_PREPARATION.md), [higher-order geometry study](research/latent_water/RICH.md) and [smoothness validation plan](research/latent_water/SMOOTHNESS.md).
* See [CompactOps](docs/v1/COMPACTOPS.md) and [single-GPU deployment](docs/v1/SINGLE_GPU.md) for the framework runtime. The water callback uses its own research checkpoints.

## Molten salt research

The [MgCl₂ guide](docs/v1/IONIC.md) includes an ASE example and CPU verification of 640 predictions. The [pilot report](research/hybrid_v2/mg_campaign/README.md) compares 16 fits on three independent melts. The primary model reduced compressed-contact force RMSE from 0.0547 to 0.0473 eV/Å and the pooled worst atomic error from 0.846 to 0.462 eV/Å. One melt had a worse maximum. These results cover one state point.

The [GPU study](research/hybrid_v2/mg_campaign/MPA32.md) distinguishes FP64, mixed precision and FP32. At 3,072 ions with C++ neighbor packing the mixed hybrid and FP32 MACE took 47.36 and 47.53 ms per step respectively. Treat that comparison as a tie.

Run `python research/hybrid_v2/mg_campaign/replay.py` from the checkout with NumPy installed to verify the evidence offline. The [research overview](research/hybrid_v2/README.md) covers earlier experiments and limitations.
