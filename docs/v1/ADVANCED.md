# Dataset revision, polar models and CUDA ensembles

These development tools use stored labels, a single GPU for resident MD and separate model formats. Keep independent confirmation and final data outside these commands.

See the [learned dispersion experiment](LATENT_WATER.md) for the optional periodic water model and controlled comparisons.

## Compare changes to training data

From the source tree, after installing the package, run this synthetic Morse example.

```bash
python examples/portable.py demo-solid solid
compact-mlff portable import demo-solid/recipe.json demo-solid/data
compact-mlff study develop demo-solid/data/study.yaml demo-solid/analysis
compact-mlff study verify demo-solid/analysis
```

For water or another fixed composition, use a [stored development study](PORTABLE.md) with at least four independent pool groups, separate validation groups and sufficient budget to represent all groups. The workflow uses the scientific replay partition and seed 17. Training, tuning and validation are group-disjoint. See [scientific replay](SCIENCE.md) for the supported policy subset.

* `selection.json` lists frame IDs and scores before validation. Omission delta is the change in worst normalized tuning error after removing one training frame from the baseline. Positive means the frame helped. Descriptor neighbors, close pairs with energy gaps and net-force residuals are review signals. They cannot establish that a label is wrong.
* Greedy pruning tests redundant candidates while retaining a neighbor and a representative of each group and system. The baseline tuning ratio must stay at or below its original value. No source data are deleted. The table compares each available model on full and reduced sets. Among candidates within 1% of the best tuning ratio, a compatible `--prior DIRECTORY` supplies historical tuning preferences, then smaller sets and lower error win. Reuse requires compatible method, domain, state, accuracy and no historical pool overlap with current tuning or validation. Use globally unique lineage identifiers.
* `--budget 576` plans additional acquisitions in study cost units. It ranks unused pool geometries by novelty per cost, downweights well represented systems and updates coverage after each pick. This is a replay plan. It submits zero DFT jobs. Tuning and validation lineages are excluded from proposals.
* `development.json` reports validation errors for the locked fit, independent source omissions for the fixed baseline when multiple systems exist, and an energy/force scan at three scale factors. The transfer results concern the baseline. The scan is a diagnostic. Neither establishes application accuracy.

### Optional polar calculator

Install the neural extra, then repeat with a fresh output and `--polar-steps 10`. This fits an additional CPU PyTorch model with LBFGS. The model combines Gaussian charge equilibration under a total charge constraint, screened short-range repulsion, damped dispersion and invariant contractions of equivariant vectors and traceless second-rank tensors. A common energy supplies forces and strain stress. The loss uses energy per atom, centered relative errors, forces and complete compatible auxiliary labels when available. Dipoles are isolated-system eÅ about the input origin. Stress is periodic ASE stress in eV/Å³. The optional model is evaluated separately from selection.

```python
from compact_mlff.science.polar import Polar
from compact_mlff.study.storage import read
atoms.calc = Polar(read("runs/polar/polar.json"))
print(atoms.get_charges(), atoms.get_potential_energy())
```

Use matching species, electronic state and boundary conditions. The neutral periodic kernel uses a finite reciprocal sum with indices from −3 to 3 per axis by default. Check convergence with cell size and shell before physical interpretation. The dense solve scales cubically with atom count. The analytic terms use illustrative parameters and the learned scalar channels are small. This ASE prototype has no native LAMMPS export.

## Build and run LAMMPS

Use the [matching shared LAMMPS and MPI build](CAMPAIGN.md). The installed wheel contains native sources. Choose the architecture for your GPU.

```bash
compact-mlff study runtime-build build/pair --cuda --architecture 86 \
  --compiler "$(command -v nvcc)" --lammps-include "$LMP_SRC/src" \
  --lammps-library "$PWD/build/lmp/liblammps.so"
```

Keep the resulting shared library and plugin together. Rebuild both when upgrading. Add these fields to a complete campaign policy and point its plugin field to the rebuilt module.

```yaml
resident: true
ensemble: NPT
temperature_K: 300
pressure_bar: 1
steps: 50
segments: 10
graph: true
precision: auto
max_temperature_factor: 4
max_volume_factor: 1.5
```

```bash
compact-mlff study campaign campaign.yaml runs/water-md --gpu 1
# After completion
compact-mlff study verify runs/water-md
```

Ordinary NVE remains the default. Resident integration supports a single CUDA rank, periodic metal units, atomic radial, angular or message models and restricted triclinic cells. All reciprocal plane heights must exceed twice the cutoff plus twice the selected skin (default 0.5 Å). The implementation caps blocks at 100,000 steps, atom counts at 40,000 and neighbor rows at 256. These are guards. The largest tested system contained 5,184 atoms. Rebuilds use fractional linked cells. Block size uses the CUDA occupancy heuristic. Graph capture is optional. See [CompactOps-MD](SINGLE_GPU.md#compactops-md-kernel-selection) for resident kernel, graph and skin selection.

NVT adds an Ornstein–Uhlenbeck velocity refresh after velocity Verlet with 0.1 ps damping. NPT adds isotropic Monte Carlo moves every ten steps with uniform log-volume increments in ±0.003. Specify multiples of ten steps. Moves include the volume Jacobian and pressure work. Excessive shrinkage or a narrow cell aborts the segment. This scheme has no independent shear control. In direct LAMMPS input the corresponding command is `compact_md 50 300 1 1.0 37123 1` for steps, temperature, barostat switch, pressure, seed and graph switch. Use a new seed per block. Run zero steps before and after as in the [NVE example](SINGLE_GPU.md).

Automatic precision runs paired 30-step NVE probes. Mixed neural arithmetic must pass the initial FP64 check, endpoint position and velocity tolerances, drift agreement and a 5% median speed advantage. Probe timings are noisy. Inspect `precision.json`. Keep `precision: double` for calibrated or reference-labeling campaigns. An execution failure stops the run. Only numerical parity rejection triggers precision fallback.

At segment boundaries the campaign checks temperature and volume relative to the requested temperature and initial volume. Energy drift is gated only for NVE. Accepted endpoints appear in `trajectory.extxyz` with model hashes. Use `--resume` with identical inputs for recovery. Split trajectories on model changes before physical analysis.

## Observables and distance umbrellas

For the example above at 0.25 fs per step, frames are 12.5 fs apart.

```bash
compact-mlff study water-properties runs/water-md/trajectory.extxyz water.json --spacing-fs 12.5
compact-mlff study wham windows.json pmf.json
```

Water analysis requires at least four equally spaced frames with consistent atom order and fixed water topology. Sample often enough to resolve periodic image crossings. It computes density, O–O RDF, coordination within 3.5 Å, geometric hydrogen bonds, center-corrected oxygen MSD and optional velocity power. The short-lag slope is an apparent diffusion estimate. Use equilibrated runs, independent blocks and finite-size checks before quantitative interpretation. Optional `--limits ranges.json` accepts ranges such as `{"density_g_ml":[0.95,1.05]}`. These are user-defined checks.

For ASE sampling use `Umbrella(base, i, j, center, k)` from `compact_mlff.science.sampling` with zero-based atom indices, center in Å and spring constant in eV/Å². Use fixed cells and collect the minimum-image distance in each equilibrated window. A small input format example follows.

```json
{"samples":[[1.0,1.1,1.2],[1.1,1.2,1.3]],"centers":[1.05,1.25],"k":1.0,"temperature":300,"bins":4}
```

Histogram WHAM rejects disconnected windows and nonconvergence. The PMF is in eV relative to the smallest populated-bin value and includes the distance-coordinate measure. There is no radial Jacobian correction or statistical uncertainty estimate.
