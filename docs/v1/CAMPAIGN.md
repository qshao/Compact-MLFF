# Monitored LAMMPS campaigns

Use `compact-mlff study campaign` to fit or load a periodic model, sample configurations with LAMMPS, screen unsupported environments, and optionally revise the training set and force field. All decisions are development decisions. The campaign never imports a final confirmation file or promotes an application model.

See [single-GPU and calibration options](SINGLE_GPU.md) for resident integration, calibrated neural force bounds and archived QE provenance.

## Build the native pair style

Use a trusted source checkout, Python 3.11 or newer, the neural extra, a C++17 compiler, MPI, OpenMP, OpenSSL development headers and CMake. These Linux commands assume a clean LAMMPS source tree at `$LMP_SRC` and a shared SMALLBIG build. Use matching MPI, compiler, LAMMPS sources, libraries and executable. The tested version was 22 Jul 2025 Update 4 with MPICH 4.3.2.

```bash
python -m pip install '.[neural,test]'
cmake -S "$LMP_SRC/cmake" -B build/lmp -DBUILD_MPI=ON -DBUILD_SHARED_LIBS=ON -DPKG_PLUGIN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/lmp --parallel 4
cmake -S src/compact_mlff/runtime/native -B build/pair -DCMLFF_LAMMPS=ON -DCMAKE_BUILD_TYPE=Release -DLAMMPS_INCLUDE_DIR="$LMP_SRC/src" -DLAMMPS_LIBRARY="$PWD/build/lmp/liblammps.so"
cmake --build build/pair --parallel 2
export CMLFF_LMP="$PWD/build/lmp/lmp"
export CMLFF_PLUGIN="$PWD/build/pair/compactplugin.so"
python -m pytest -q tests/test_campaign.py tests/test_runtime.py
```

For CUDA, add `-DCMLFF_CUDA=ON -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_ARCHITECTURES=86` to the pair configuration with an architecture appropriate to your GPU. Keep libcompactmlff.so beside compactplugin.so. Check resolved libraries with ldd. Use paths without spaces or shell metacharacters. The wheel includes build sources. The external LAMMPS and MPI installations are separate.

## Run a complete synthetic example

```bash
python examples/campaign.py example "$CMLFF_LMP" "$CMLFF_PLUGIN"
compact-mlff study campaign example/campaign.json runs/example
compact-mlff study verify runs/example
```

This example imports synthetic periodic NaCl geometries with analytic Morse labels. It searches compact networks, uses the memory objective, and deliberately sets a narrow descriptor threshold to exercise revision. The tested CPU run acquired two structures and accepted two retrained candidates. Other environments may choose different winners. Inspect campaign.json, the round decisions and the verified label receipts. This example is a software test.

## Configure a development study

Supply a JSON or YAML file. Paths resolve relative to that file. Use exactly one of `search` (inline [automatic training policy](AUTO.md)) and `auto` (a verified directory from study auto). Use a separate study auto run for native-timed selection. For example, the following monitoring policy uses an existing search.

```yaml
study: water/study.yaml
auto: runs/search
lmp: build/lmp/lmp
plugin: build/pair/compactplugin.so
start: first
segments: 5
steps: 20
dt_fs: 0.25
temperature_K: 300
seed: 37123
radius: 0.15
spread_meV_A: 200
drift_meV_atom: 1.0
attempts: 4
min_contact_A: 0.5
displacement_A: 0.05
replicas: []
blocks: 3
```

Start from the first training frame or name a training ID. The campaign checks the original source hashes, group roles, winner and runtime identities. Supply at least two training groups and separate tuning groups. It supports neutral closed-shell periodic radial, angular and single-rank message models with fixed composition and restricted triclinic or orthogonal cells. An unsupported winner stops execution. The [single-rank callback](RUNTIME.md#lammps) remains available separately for message-passing models.

On a configured Linux workstation use `compact-mlff study campaign policy.yaml runs/water-md --gpu 1` for a logged systemd user service with one GPU lease. For an interrupted job repeat the original command with `--resume`. Resume uses completed segments, binary restart files, saved reference receipts and epoch checkpoints. Keep the executable, model, libraries, source code and policy unchanged. An interrupted QE request without a verified receipt needs manual cost reconciliation. The service handles a single physical GPU. CPU commands run in the foreground.

### Diagnose a stopped campaign

For a project with completed LAMMPS blocks, give the command the md subdirectory. For a standalone campaign use its output directory directly. Keep the new replay directory outside the evidence being checked.

```bash
compact-mlff study diagnose project-result/md replay
compact-mlff study verify replay
```

Add `guard: {}` to a new campaign to monitor physical signals in double precision. Guarded repair compares output-layer and full-network updates against prior labels before replay. Without a funded reference, inspect the saved proposals before deciding which structures to label. For nonresident sampling, `skin: auto` compares three neighbor skins on the initial structure. See [guard settings and rollback](REPAIR.md).

### What triggers a revision

* The controller checks the start and end of each NVE segment. It monitors the largest per-atom distance to training environments and the largest force disagreement from a separate group-jackknife radial estimator. These are uncalibrated indicators. A threshold crossing inside a segment can be missed. Shorten the segment for finer monitoring. Choose thresholds using development groups.
* An explicit drift failure stops the run. A failed support check pauses trajectory advancement. The controller screens the flagged structure and local displacements of the worst atom for contacts and geometric duplicates. The distinct flagged endpoint takes priority, followed by proposals ranked by risk. Source groups follow the original training parent.
* With no reference configured, the campaign saves proposals and returns STOP_UNSUPPORTED. Enabling a reference requires positive max_labels and max_cost. The budget counts new labels and cost per atom times atom count. Only one candidate per triggered round receives a label. A budget shortfall returns STOP_BUDGET.
* For live periodic QE, provide `reference` with engine `qe`, positive `cost`, and the full settings mapping used by the existing GPUReference adapter. The stored method ID must equal the exact engine fingerprint, including the implementation and pseudopotentials. Use an explicitly budgeted GPU service. The synthetic example permits only its matching Morse recipe. Never rewrite old method IDs to force a match.
* The student refits on CPU with the original architecture and frozen prior for `epochs` (default five). The original training pool grows with verified acquisitions. Tuning labels remain outside fitting. The new worst normalized tuning error must improve, every represented system must meet its limits without regression in its maximum ratio, and the revised support check must pass. A trial replays from the last accepted checkpoint and must pass support and drift checks. ROLLBACK preserves the prior active model and stops the campaign. Changing models creates a new energy reference for dynamics. Do not join different-model segments for physical-property analysis.
* The active path in campaign.json points to a development .cmlff file. Repeated tuning, short dynamics and proxy risk provide no independent accuracy guarantee. Keep independent confirmation and physical-property qualification separate.

The optional replicas list runs a timing experiment on the initial training geometry before monitoring. Each integer n creates an n × n × n cell with ten warmup steps and the configured number of timed blocks. These separate unmonitored NVE runs are performance probes. Rates exclude startup, monitoring, reference calls and retraining.

## Use the plugin directly

```text
plugin load /absolute/path/to/compactplugin.so
units metal
atom_style atomic
boundary p p p
read_data water.data
pair_style compactmlff cpu
pair_coeff * * water.cmlff H O
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
velocity all create 300 37123 mom yes
fix integrate all nve
timestep 0.00025
run 100
```

Run with `mpiexec -n 2 "$CMLFF_LMP" -in run.in` for two CPU ranks. For a CUDA build replace cpu with cuda and mask exactly one distinct GPU per local rank before launch. The plugin checks visible device UUIDs. Use a scheduler that allocates those devices. Always specify the pair style and coefficients again after read_restart. Direct LAMMPS input bypasses campaign monitoring.

The plugin requires full periodicity, metal units, atomic style, Newton pair communication, all atoms included and no exclusions. It returns global potential energy and virial. It rejects per-atom tallies and hybrid styles. Message-passing models require a single rank and use a global periodic graph. See [project configuration](PROJECTS.md) for resident and search options. For radial and angular models each rank computes contributions from its own central atoms and LAMMPS returns ghost forces to their owners. The CUDA path keeps the list on the device between rebuilds, reuses coordinate storage and fuses buffer initialization. LAMMPS still integrates on the host and builds the binned neighbor lists. Each step transfers coordinates and returns results. The separate compact_nve command provides device-resident NVE blocks on one GPU. Multi-GPU scaling remains unverified.

### Measured CPU and GPU scaling

The archived 64-water system and its eightfold periodic replica ran with one thread per MPI rank. The GPU column used one MPI rank and physical GPU 1, an RTX A6000. Median steps per second across three 50-step blocks after ten warmup steps follow. The sample is too short to extrapolate to sustained performance.

| Model | Atoms | CPU one rank | CPU two ranks | CUDA one rank |
|---|---:|---:|---:|---:|
| Radial | 192 | 203.14 | 350.13 | 1,932.68 |
| Angular | 192 | 97.22 | 168.23 | 984.10 |
| Radial | 1,536 | 28.20 | 57.45 | 471.26 |
| Angular | 1,536 | 13.91 | 27.86 | 282.61 |

Against the separate serial CPU evaluator the maximum initial deviations were below 4e-14 eV/atom, 8.2e-14 eV/Å and 6e-11 bar. After 160 steps, the maximum coordinate difference from the one-rank CPU trajectory was below 4e-14 Å. These tests use the same model weights. The earlier [CUDA timing](ACCELERATORS.md) measured the callback and does not establish plugin throughput.
