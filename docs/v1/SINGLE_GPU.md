# Single-GPU NVE, neural force bounds and live QE revision

These are optional extensions to the [LAMMPS campaign](CAMPAIGN.md). Use a clean rebuild of both libcompactmlff and compactplugin from the same source revision. Version 1.0.0rc12 adds the compact_nve command and the cmlff_nve C entry point. Earlier plugins do not provide them.

## CompactOps-MD kernel selection

Rebuild the native library and LAMMPS plugin together with CUDA enabled. Add the following settings to an existing [campaign](CAMPAIGN.md) to test the available CUDA kernels on the starting structure.

```yaml
resident: true
resident_kernel: auto
skin: auto
graph: auto
precision: double
```

| resident_kernel | CUDA execution |
|---|---|
| classic | Original width-specialized kernels. The default for resident runs |
| warp | One warp per site evaluates the hidden layers, activation derivatives and descriptor adjoints |
| tiled | Shared-memory neighbor rows feed a fused descriptor and neural network kernel |
| paired | Warp network with one force calculation per unordered pair. Both directed descriptor gradients contribute |
| half | Store one copy of each neighbor pair. Share the basis and geometry across both atoms and reuse message weights within a force evaluation |
| auto | Compare the five modes on this GPU and retain classic unless a faster candidate passes the checks |

Auto uses the same initial velocities, 20 warmup steps and three 50-step NVE blocks per kernel. It compares median rates, minimum-image endpoint positions, velocities in ASE units and per-atom drift. A candidate must beat classic by more than 3% and stay below 1e-7 Å, 1e-6 ASE velocity units and 1e-6 meV/atom drift difference. Inspect `resident.json` and the five `kernel-*` directories. Device identity, model and binary hashes are bound to the run. The selection applies to that campaign, including restarts. For another model, box size or GPU, run a new comparison.

Tuning is sequential. The kernel probe uses graph capture when graph is auto and a 0.5 Å skin when skin is auto. Resident skin tuning compares 0.5 and 0.3 Å. Fixed values of 0.3, 0.5 and 0.8 Å are supported when every reciprocal cell height exceeds twice the sum of cutoff and skin. A displacement of half the skin triggers a rebuild. The next probes compare graph replay and optionally mixed neural precision. Choose `precision: auto` only for eligible unguarded campaigns without reference labeling or calibration. Short probes can cost more than a short production run. Pin already qualified settings for repeated work.

With the rebuilt plugin, the optional last two arguments of `compact_md` select the kernel (0 classic, 1 warp, 2 tiled, 3 paired, 4 half) and skin in Å. For example, `compact_md 50 0 0 1.0 37123 1 1 0.5` uses warp and graph replay for 50 NVE steps. The original six arguments remain valid. The corresponding extended C function is `cmlff_md_ex`. No PyTorch installation is required inside LAMMPS.

The accelerated modes capture four complete steps per replay for NVE and NVT when possible, then execute any remaining steps directly. NPT captures one step and retains the ten-step volume schedule. Resident kernels skip intermediate virial writes. LAMMPS recomputes full energy, forces and virial at block boundaries. Use ordinary LAMMPS integration when per-step observables or fixes are necessary.

## Which neighbor list is used?

For ordinary MD and the `run 0` evaluations surrounding resident blocks, use LAMMPS `neighbor 0.5 bin` and `neigh_modify every 1 delay 0 check yes`. LAMMPS owns the cell bins, full neighbor list and rebuild decisions. The plugin already uses that list for radial and angular models. With atom IDs enabled it now also uses it for single-rank message models. Rebuild both native components together to enable this automatically.

Each periodic ghost maps to the physical atom with the same tag. The plugin preserves the shift of each image, including multiple images of one atom. Messages share the owner's hidden state. Forces return directly to their owners and the ghost entries are zeroed to avoid counting a force twice. The plugin refreshes the mapping on rebuilds and cell changes. Message models still require a single rank. With IDs disabled they fall back to the internal periodic search.

The C interface `cmlff_message_list` accepts a full symmetric list and image owners. Supply all rows again if the cell, image assignments, neighbor list or atom order changes. Between rebuilds, null offsets reuse the last list and shifts. The standalone `cmlff_compute` entry point remains available without LAMMPS.

Inside `compact_md`, positions and cell updates live on the GPU. The plugin uses its own linked cells there because a host list can become stale before the block ends. Resident rates exclude the surrounding LAMMPS calculations. Use process wall time to measure the effect of sharing lists at block boundaries.

## Larger periodic systems

Set `resident_kernel: half` to run the half neighbor list explicitly, or use `auto` to compare it with the other kernels. Rebuild the plugin and library together before using the five-way selector. The original default and the first four kernel numbers stay unchanged. Archived four-way campaigns remain verifiable.

One warp per atom scans neighboring cells during a rebuild. Each atom still counts every neighbor against its row limit. Only the lower-index endpoint stores the pair. Every force evaluation recomputes the minimum-image vector and distance from current coordinates, including after volume changes. The two atoms share the radial basis. Angular moments have opposite signs, and the message model reuses the pair weight for forward and reverse exchange. The cache never carries a geometry across steps.

The list uses the existing index storage. The geometry workspace reserves 32 bytes per possible pair, plus 8 bytes for message models. At 3,072 atoms and the 256-neighbor cap, this adds 12 MiB for radial or angular models and 15 MiB for message models. CUDA allocations may remain reserved until the model context is released.

To check a CUDA build on a free physical GPU 1, run the optional tests from the repository root.

```bash
CUDA_VISIBLE_DEVICES=1 CMLFF_TEST_CUDA_LIBRARY="$PWD/build/libcompactmlff.so" python -m pytest -q tests/test_half_list_cuda.py
```

For direct LAMMPS use, `compact_md 500 0 0 1.0 37123 1 4 0.5` selects 500 NVE steps with graph replay and a 0.5 Å skin. Keep the surrounding initialization and block checks below. Compare equal step counts and block lengths because command timing includes setup and transfers.

## Keep an NVE block on the GPU

Add `resident: true` to the campaign YAML, build with CUDA enabled, and use a single visible GPU on the Linux workstation. With a compatible study and an available physical GPU 1, run

```bash
compact-mlff study campaign policy.yaml runs/resident --gpu 1
# After the service completes
compact-mlff study verify runs/resident
```

For current ensemble settings see [CUDA ensembles and cell limits](ADVANCED.md). The following limits describe rc12. The default remains ordinary LAMMPS integration. Resident mode uses one LAMMPS rank, FP64 radial or angular inference, periodic orthogonal boxes, atomic style and metal units. Use 2 to 4,096 atoms, positive masses, and box lengths strictly exceeding twice the sum of the model cutoff and the 0.5 Å neighbor skin. A row holds at most 256 neighbors including the skin. Overflow, near-overlaps below 0.35 Å or invalid states abort the block. The device rebuild checks displacements against 0.25 Å and scans all pairs on rebuild. This favors compact systems.

LAMMPS prepares the initial state and supplies masses, the timestep and the force conversion. CUDA executes both velocity Verlet kicks, the drift, minimum-image neighbor rebuilds and all force evaluations inside a block. Positions, velocities, forces and neighbor indices stay on the GPU during those steps. LAMMPS retrieves the endpoint, updates image flags, recomputes observables and writes a restart. Campaign monitoring and restart recovery occur at segment boundaries. A process interruption replays the incomplete segment. No intermediate thermostat, constraint, fix, dump or uncertainty callback runs inside the block. Shorten the segment if earlier intervention is important.

For direct LAMMPS input, keep the plugin and pair setup from the guide, use `pair_style compactmlff cuda`, then use the following sequence without any fixes.

```text
timestep 0.00025
velocity all create 300 37123 mom yes
run 0
compact_nve 50
run 0
write_restart next.bin
```

### Development measurements

A single RTX A6000 ran the same radial and angular weights and starting structures as the preceding plugin checks. Each measurement used 10 warmup steps followed by three blocks of 50 steps at 0.25 fs. Rates are median steps per second.

| Model | Atoms | Earlier LAMMPS CUDA run loop | Resident block |
|---|---:|---:|---:|
| Radial | 192 | 1,933 | 3,342 |
| Angular | 192 | 984 | 1,485 |
| Radial | 1,536 | 471 | 898 |
| Angular | 1,536 | 283 | 410 |

The resident timer includes the device allocation, transfers at block boundaries and integration command. It excludes surrounding run-zero evaluations, file I/O, monitoring, labeling and training. The earlier column used LAMMPS loop timing. The two timings were collected separately. Measure the entire campaign before estimating wall-time savings. After 160 steps, maximum position differences against one CPU rank were below 4.7e-14 Å modulo periodic images. Maximum velocity differences were below 1.6e-11 Å/ps. A separate 64-water run passed two 20-step segments including a restart. These are short numerical checks.

## Calibrate the deployed neural force predictor

To try a complete synthetic example with no DFT calls, use the environment variables and installation from the campaign guide.

```bash
python examples/campaign.py synthetic "$CMLFF_LMP" "$CMLFF_PLUGIN" --calibrate
compact-mlff study campaign synthetic/campaign.json runs/calibrated
compact-mlff study verify runs/calibrated
```

To use existing data, add a calibration section to your policy. The following example permits monitoring only. With revision enabled, provide one independent file for the initial model and one for each possible revision, up to the smaller of max_labels and segments.

```yaml
calibration:
  files: [calibration-0.extxyz]
  coverage: 0.95
  floor_meV_A: 1.0
  limit_meV_A: 100
```

Each frame must have ASE forces in eV/Å, matching state, atom count and composition, and metadata `role=calibration scope=development units=ase converged=T`, the same method ID as the stored study, and a group_id identifying its trajectory. Use genuinely independent groups, without overlap with training, tuning, validation, other calibration files or final confirmation. Retain whole trajectories in one group. The loader rejects repeated geometries and reused group IDs. Statistical independence cannot be established from IDs alone.

The deployed model supplies the point estimate. The spread is the Euclidean norm of the componentwise standard deviations of its force and those from up to three distinct exportable training trials in filename order, with a positive floor. The score is the maximum force-vector error divided by this local scale over all atoms and frames of each calibration group. At coverage c, the multiplier is sorted score number ceil((group count + 1) × c), starting at one. A finite 95% bound needs at least 19 independent groups. Too few groups stop execution. The upper bound, radial spread and descriptor distance can each trigger intervention. Check calibration.json and the round decisions for the model digest, scores, multiplier and predicted maximum.

This is a group split-conformal procedure for a fixed predictor under exchangeability. Shifted chemistry, adaptive MD, repeated monitoring and model selection can invalidate nominal coverage. The synthetic exercise recalibrated after both updates using 19 fresh groups per model. All 100 additional synthetic draws fell inside the initial bound. The water study lacks enough independent groups. Its controller used the radial and distance checks alone.

## Recover the exact QE recipe

For a verified development calculation, save just the provenance object from its result.json as qe-provenance.json. Keep its original settings and file hashes. A campaign accepts the following optional policy fields.

```yaml
max_labels: 1
max_cost: 192
reference:
  engine: qe
  cost: 1
  provenance: qe-provenance.json
```

This example budgets one new label for 192 atoms. The archived provenance hash, stored method ID and currently resolved GPUReference fingerprint must all match. The implementation fingerprint includes absolute paths. Moving a checkout or changing an adapter may require returning to the exact original environment. Keep the raw calculation and its XML. The controller checks XML convergence and compares the XML energy and forces against the exported label before training. It requires absolute differences below 1e-6 eV and 1e-6 eV/Å respectively. Verification repeats the checks. Retain the logs for scientific review.

In the 64-water exercise, the exact original QE 7.6 PBE recipe used 75/600 Ry cutoffs and Gamma-only sampling. One flagged endpoint converged in 32 iterations. The shutdown log included IEEE invalid, division-by-zero and inexact warnings. The XML and text results agreed within 5.77e-8 eV and 1.29e-7 eV/Å. This check establishes consistency of the exports. It does not explain the warnings. The retrained candidate slightly worsened tuning force RMSE from 202.52 to 202.59 meV/Å. The controller returned ROLLBACK and retained the original active model. Keep the new label as development evidence and review the raw calculation before broader reuse.
