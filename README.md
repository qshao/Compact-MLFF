# Compact-MLFF

[![CPU studies](https://github.com/qshao/Compact-MLFF/actions/workflows/ci.yml/badge.svg)](https://github.com/qshao/Compact-MLFF/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-24705a)](LICENSE)

**Design a compact machine-learned force field within a labeling budget.** Start with structures from classical MD, a trained potential or a geometry generator. Request reference energies and forces for selected structures, compare small models and see which ones meet your limits.

[First study](#first-study) · [Examples](#choose-an-example) · [Configuration](docs/v1/CONFIGURATION.md) · [Python API](docs/v1/API.md) · [GPU setup](docs/v1/GPU.md) · [FAQ](docs/v1/FAQ.md)

**Primary MD engine** · [LAMMPS pair style and monitored campaigns](docs/v1/CAMPAIGN.md) · [Single-rank callback](docs/v1/RUNTIME.md#lammps)

**New in 1.0.0rc15** · [Diagnose instability, test repairs and compare transfer](docs/v1/REPAIR.md)

**From 1.0.0rc14** · [One-command projects, coverage and monitored model selection](docs/v1/PROJECTS.md)

**From 1.0.0rc13** · [Dataset revision, polar models, CUDA ensembles and sampling](docs/v1/ADVANCED.md)

**From 1.0.0rc12** · [Single-GPU NVE, neural force bounds and live QE revision](docs/v1/SINGLE_GPU.md)

**From 1.0.0rc10** · [Faster native CUDA inference and optional cuPotential checks](docs/v1/ACCELERATORS.md)

**From 1.0.0rc8** · [C++ and CUDA runtime](docs/v1/RUNTIME.md) · [64-water performance](docs/v1/RUNTIME_WATER64.md)

**From 1.0.0rc7** · [Automatic neural training](docs/v1/AUTO.md) · [64-water GPU pilot](docs/v1/AUTO_WATER64.md)

**From 1.0.0rc6** · [Grouped scientific campaigns](docs/v1/SCIENCE.md)

**From 1.0.0rc5** · [Import a dataset](docs/v1/PORTABLE.md) · [Compare acquisition policies](docs/v1/UNCERTAINTY.md) · [Results and limitations](docs/v1/RESULTS.md) · [Additional DFT labels](docs/v1/DFT_SUPERVISION.md)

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

The CPU workflow runs on Linux. CI covers Python 3.11, 3.12 and 3.13. It needs no GPU, downloaded model or electronic structure package. Use a fresh directory and an internet connection for installation.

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

Version **1.0.0rc15** is a research preview. No qualified potential is distributed. In an earlier water study a development winner missed the independent dimer force threshold. The small periodic replay showed no advantage for adaptive acquisition. See the [results and limitations](docs/v1/MANUSCRIPT.md) before interpreting a match.

- [Architecture](docs/v1/ARCHITECTURE.md), [plugin guide](docs/v1/PLUGINS.md) and [contributing](CONTRIBUTING.md)
- [Engineering review](docs/v1/REVIEW.md), [third-party notices](THIRD_PARTY.md) and [citation metadata](CITATION.cff)
- [Releases](https://github.com/qshao/Compact-MLFF/releases) and [issue tracker](https://github.com/qshao/Compact-MLFF/issues)

For a downloaded wheel use `python -m pip install ./compact_mlff-1.0.0rc15-py3-none-any.whl`. The full source ZIP includes notebooks, tests and examples. GPU reference engines and native training packages require separate setup.
