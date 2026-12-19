# Running your first studies

Use a new output folder for each experiment. Commands below assume an activated environment and the extracted repository. No GPU, downloaded models or DFT labels are needed for the first three sections.

## 1. Installation and prediction

Use the installation in the README. To reproduce the tested CPU dependency set on Linux x86_64 CPython 3.11, start with an empty virtual environment and use the following alternative.

```bash
python -m pip install --only-binary=:all: --require-hashes -r docs/v1/requirements-linux-py311.txt
python -m pip install --no-build-isolation --no-deps .
python -m pip check
compact-mlff --version
compact-mlff study init argon
compact-mlff study plan argon/study.yaml
compact-mlff study run argon/study.yaml argon-run
compact-mlff study verify argon-run
python -c 'from ase.io import read,write; write("single.xyz",read("argon/argon1-valid.extxyz",index=0))'
compact-mlff study predict argon-run/model single.xyz
```

Expect a synthetic match. The input includes two argon cluster sizes and two Morse recipes. The model directory contains a passport and a potential. Move them with the inventory as a unit. Verification checks content consistency. Obtain bundles from trusted sources because a party able to rewrite all files can also replace their checksums.

## 2. Expand geometric coverage without labels

```bash
compact-mlff study init proposals --example geometry
compact-mlff study generate proposals/generation.yaml generated
compact-mlff study verify generated
```

Inspect the selected structures, parent groups, rejection counts and zero label calls in `generated/generation.json`. Specify molecular blocks in atom order. Vary operations and mode quotas to sample compressed contacts as well as near-equilibrium structures. Stress cases must still pass contact and connectivity checks. Inspect unusual structures before requesting labels. Passing a distance screen gives no guarantee of electronic stability.

## 3. Adaptive labels and multiple compositions

```bash
compact-mlff study init adaptive --example adaptive
compact-mlff study run adaptive/study.yaml adaptive-run
compact-mlff study verify adaptive-run
compact-mlff study init mixed --example mixture
compact-mlff study run mixed/study.yaml mixed-run
compact-mlff study verify mixed-run
```

Open the generated settings editor in the adaptive input directory or edit YAML. The adaptive example checks lower-cost labels against target anchors. The mixed example uses synthetic water, ethanol and mixed clusters. Compare coverage with error ratios in the HTML report. If a required gate fails, expect `NO_MATCH` and no export. Preserve the result. For interrupted jobs, repeat the run command with `--resume` and unchanged inputs, code and plugins.

## 4. Substitute your own data

Separate entire trajectories into development pool and validation groups before exporting. Store ASE ExtXYZ with role `pool` or `valid`, a nonempty `group_id` identifying each source, and the same `method` identifier on every stored frame. Retain total energy in eV and forces in eV/Å. Never use frozen test records here. For a single cluster type, save this example as study.yaml beside the two files. Choose limits before inspecting confirmation data.


```yaml
scope: development
seed: 431
systems:
  cluster: {pool: cluster-pool.extxyz, valid: cluster-valid.extxyz, weight: 1.0}
target: reference
methods:
  reference: {engine: stored, id: my_dft_recipe_v1, cost: 1}
models:
  small: {family: pair, width: 6}
  large: {family: pair, width: 16}
accuracy:
  energy_meV_atom: 3
  force_meV_A: 80
  worst_meV_A: 300
  method_fraction: 0.25
budget: {calibration: 3, rounds: 2, batch: 2, max_calls: 20, stop_when_met: false}
cutoff: 5.0
radius: 0.15
```


Run plan, run and verify as above with fresh output. For a fixed atom count and a stored level, use `compact-mlff study benchmark study.yaml replay --seeds 17 41 73` for a retrospective equal-label comparison of the four built-in policies. Use a configuration without plugins. For a qualifying development result, use `compact-mlff study confirm study.yaml result-dir independent.extxyz check-dir`. Supply disjoint groups with role `confirmation`, the matching system name and method identity, and original energies and forces. Confirmation never fits offsets. A missed limit remains a failed result.

## 5. Optional GPU references

Start in the portable repository. Copy `configs/gpu_engines.example.yaml` to `configs/gpu_engines.yaml` and set `COMPACT_MLFF_ROOT` to the absolute repository directory. Replace every placeholder with your separately installed Linux runtime and validated recipes. The molecular template uses GPU4PySCF and GPU xTB. Periodic QE requires its executable, pinned runtime and compatible pseudopotentials. LAMMPS is available via the standalone reference command. Check `compact-mlff-reference --help`.

Use `compact-mlff study init molecule --example molecule`, then plan the configuration. For an equipped system with NVIDIA tools and persistent systemd user services use `compact-mlff study submit molecule/study.yaml molecular-run --gpu 0`. Keep the returned service receipt and log. Use one intensive workload per physical GPU. Check `compact-mlff study status molecular-run` and verify after completion. A service surviving logout requires host support. No external engine or native training environment is installed by the base wheel.

## 6. Screen a stored dataset for transfer

From the source root with the base package installed, use a fresh directory for the synthetic solid. If you already imported the README solid example, skip the first two commands. The local arm uses the CPU and stored labels.

```bash
python examples/portable.py runs/solid solid
compact-mlff portable import runs/solid/recipe.json runs/solid/data
cat > transfer.yaml <<'YAML'
studies:
  solid:
    study: runs/solid/data/study.yaml
    phase: crystal
polar: false
YAML
compact-mlff study transfer transfer.yaml screen
compact-mlff study verify screen
```

Expect `winner` to be `local` and `application_validated` to be false. The phase and formula tables are empty because the example supplies one of each. To exercise exclusion, add a second study with disjoint groups and a genuinely different phase or empirical formula. Use compatible reference conventions. See the [transfer requirements](REPAIR.md).

For an end-to-end project, follow the [project walkthrough](PROJECTS.md). To diagnose an existing MD run, use the [campaign guide](CAMPAIGN.md).
