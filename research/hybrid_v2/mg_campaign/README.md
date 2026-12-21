# Targeted Mg–Mg coverage in liquid MgCl₂

This opt-in experiment extends the [module comparison](../revisit/README.md). It asks whether missing close Mg–Mg examples account for large atomic errors and whether the same model can be run efficiently at larger cell sizes.

[Protocol](PROTOCOL.md) · [Secondary diagnostics and numerical tolerances](DIAGNOSTICS.md)

**Finding.** Targeted data improved compressed-contact errors on the three new melts. The frozen primary passed this pilot. FP64 speedups are specific to precision and hardware. FP32 MACE was faster on the four smaller sizes and close to the hybrid on the largest. Full numbers and the precision sensitivity are below.

[Explore all fits and timings](report.html) · [Independent results](evidence/independent.json) · [Timing audit](evidence/scaling/v1/2000steps/audit.json)

## Study design

The archive contains 256 training configurations from 13 melts and 16 previous Mg–Cl perturbations. Eight training melts supply one additional ordinary structure each. Moving the closest pair symmetrically along its minimum-image direction gives a matched compressed structure at 2.40 or 2.60 Å. The ordinary structures were also selected for relatively close contacts. They represent a matched control, so this comparison cannot establish superiority over random acquisition in general.

All four representations share formal ionic electrostatics, a converged variational charge and dipole response, 702 local coefficients, an Mg–Cl coordination correction and contact constraints. The control has those terms alone. The cl_margin variant adds Cl–Cl splines and stronger Mg–Mg force ordering. The cl_angular variant adds Cl–Cl splines and higher moments with the original margin. The both variant adds both like-ion spline families. Each representation is evaluated unchanged and with eight ordinary, eight compressed or all 16 additional training labels. The earlier loss on Mg–Cl differences stays fixed. The new labels enter as absolute energies and forces.

Each excluded melt stays out of the training set, offsets and contact constraints for its fold. The resulting errors are development evidence because these same folds have guided earlier work. All 16 full fits and the primary choice were frozen before independent sampling. Fresh labels are evaluation-only. Revisions require fresh confirmation.

## Development results

Force RMSE is over Cartesian components. P95 and maximum are over atomic vector norms. The pair-change error is the RMSE of the predicted change in half the signed separating force difference projected on the Mg–Mg axis. The table uses eV/Å throughout.

| Representation and additions | Archive RMSE | Archive max | Compressed RMSE | Compressed max | Pair-change RMSE |
|---|---:|---:|---:|---:|---:|
| cl_margin none | 0.04698 | 0.506 | 0.05988 | 0.842 | 0.4327 |
| cl_margin ordinary | 0.04685 | 0.439 | 0.07261 | 1.244 | 0.6047 |
| cl_margin targeted | 0.04677 | 0.286 | 0.04856 | 0.262 | 0.0861 |
| cl_margin combined | 0.04675 | 0.285 | 0.04841 | 0.259 | 0.0755 |
| cl_angular none | 0.04620 | 0.561 | 0.07081 | 1.291 | 0.6299 |
| cl_angular ordinary | 0.04606 | 0.507 | 0.08362 | 1.653 | 0.7931 |
| cl_angular targeted | 0.04596 | 0.297 | 0.04730 | 0.295 | 0.0756 |
| cl_angular combined | 0.04593 | 0.293 | 0.04715 | 0.258 | 0.0569 |
| control none | 0.04702 | 0.524 | 0.06362 | 1.005 | 0.5117 |
| control ordinary | 0.04689 | 0.444 | 0.07512 | 1.328 | 0.6475 |
| control targeted | 0.04681 | 0.286 | 0.04850 | 0.263 | 0.0854 |
| control combined | 0.04679 | 0.286 | 0.04833 | 0.260 | 0.0741 |
| both none | 0.04750 | 1.220 | 0.54755 | 18.036 | 6.5868 |
| both ordinary | 0.04703 | 0.745 | 0.35809 | 11.443 | 4.2743 |
| both targeted | 0.04678 | 0.304 | 0.04826 | 0.268 | 0.0875 |
| both combined | 0.04677 | 0.296 | 0.04841 | 0.280 | 0.0988 |

The largest consistent effect was adding actual compressed geometries. For cl_margin those eight labels reduced the worst compressed error from 0.842 to 0.262 and the archive maximum from 0.506 to 0.286. All eight compressed examples improved on both force RMSE and maximum. Eight extra ordinary frames alone increased the compressed maximum to 1.244. Without close-pair training the flexible both model could reach 18.04 eV/Å even though the archive RMSE was only 0.0475.

The primary **cl_angular-combined** scored 0.258 on compressed maximum. Its advantage over cl_margin-combined at 0.259 is small. It also increased the earlier Mg–Cl probe maximum from 0.285 for the fixed comparator to 0.410. The primary passed the original absolute limits on all four development strata. The original probe set remains important when choosing which modules to investigate in a later study.

## Energy consistency and stability

The directional derivative, net-force and cutoff checks used one configuration from each of the 13 training melts and eight new compressed training geometries. The largest check discrepancy was below 6 × 10⁻⁶ eV/Å. All 39 primary repulsion scans were positive over the compressed range and had no reversals there. No DFT reference is claimed at 1.45 Å. On the eight development compression paths the primary’s worst Simpson work discrepancy was 0.00083 meV per cell. This measures internal consistency only.

The frozen primary completed 2,000 steps of 1 fs at fixed volume on the first 96-ion training frame, initialized at 1150 K. The exact FP64 GPU ASE path had a peak deviation of 0.02184 meV/atom, minimum separation of 2.002 Å and median integration time of 95.68 ms. This is a short stability screen.

## How the scalable solver works

At each step the mesh carries formal charges, species-neutral charge increments and dipoles. A cardinal spline spreads charge, and its derivatives spread the dipole components. Using the transpose for potential and field interpolation keeps the response operator symmetric. Diagonally preconditioned conjugate gradients minimize the quadratic response. The energy combines the total density at the response width with a formal-charge correction for the width difference, self subtraction, real-space complement and local response cost. Forces include the spline Hessian and the explicit derivative of the environment-dependent dipole cost. The implementation supports first position derivatives in a fixed orthorhombic cell. It does not supply stress, variable-cell dynamics or second derivatives.

The Fourier support for induction scales with the supercell repeats. CPU comparisons with dense reference inference covered all 16 new training geometries and four unchanged model families, with a 0.5 Å neighbor skin. The worst vector difference was 4.15 × 10⁻⁷ eV/Å. The mesh has small translation-dependent interpolation errors. True response residuals are checked at runtime. The solver rejects failed iterations instead of silently using the last iterate.

## Which contacts changed?

A training-only [force decomposition](attribution.py) reconstructs the held-out signed force from the saved Jacobians and each fold’s coefficients. For cl_margin, pair-change RMSE fell from 0.611 to 0.119 eV/Å at 2.40 Å and from 0.041 to 0.028 at 2.60 Å with eight compressed labels. Each distance has four distinct melts, so distance and environment are confounded.

The both model showed a larger failure. Its response RMSE at 2.40 Å was 9.310 without new training and 0.121 with the compressed additions. Over all eight pairs the RMS contribution of its explicit Mg–Mg spline to the force change fell from 0.864 to 0.195 eV/Å, while the two-body Gaussian contribution fell from 8.980 to 0.874 eV/Å. The large extrapolation involved several refitted terms. This decomposition is basis-dependent and does not isolate causal effects.

## Fresh data and independent results

Three independent MACE-MPA-0 velocity seeds started from the same pool cell. After the 1800 K melting stage and ramp to 1150 K, all three passed the established two-block liquid screen. Times were 11, 13.5, 16.5 and 19 ps per melt. Each ordinary snapshot has a paired reduction of the shortest Mg–Mg separation to 2.45 or 2.65 Å. All 24 structures were retained. All 384 frozen GPU predictions were saved before the first independent QE receipt.

GPU Quantum ESPRESSO accepted all 40 single points, including the 16 earlier development labels, in one attempt each. Total elapsed computational time summed over workers was 111.9 GPU-minutes. The maximum component mismatch between the text and XML force records was below 1.29 × 10⁻⁷ eV/Å. This checks parsing and convergence to the selected settings. It does not establish convergence with respect to basis, cell or functional.

| Fit | Stratum | RMSE | P75 | P95 | P99 | Max | Energy RMSE, meV/atom |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed cl_margin | Ordinary | 0.04449 | 0.0872 | 0.1310 | 0.1719 | 0.2767 | 1.388 |
| Frozen primary | Ordinary | 0.04337 | 0.0854 | 0.1288 | 0.1644 | 0.2581 | 1.314 |
| Fixed cl_margin | Compressed | 0.05470 | 0.0880 | 0.1467 | 0.2670 | 0.8463 | 1.225 |
| Frozen primary | Compressed | 0.04725 | 0.0865 | 0.1377 | 0.2213 | 0.4616 | 1.175 |

The primary clears the original static limits on both pooled strata and the tighter MS9 aspirations on those pooled values. The fixed comparator fails the 0.8 eV/Å maximum on compressed data. Its compressed P75 looks similar to that of the primary. This is why maximum and upper quantiles need separate reporting.

| Seed | Comparator compressed max | Primary compressed max | Primary compressed RMSE |
|---|---:|---:|---:|
| 9791 | 0.773 | 0.313 | 0.0460 |
| 9792 | 0.846 | 0.288 | 0.0446 |
| 9793 | 0.373 | 0.462 | 0.0509 |

On 9793 the primary worsened the maximum and missed the aspirational 0.05 RMSE. Overall the primary improved the maximum and component RMSE on ten of twelve compressed cases. The pair-change RMSE fell from 0.346 to 0.182 eV/Å. The primary’s worst work discrepancy over the compression paths was 0.0071 meV per cell. None of the twelve primary paths had a decreasing separating force under compression.

**Matched-budget check.** Keeping cl_margin fixed and adding eight ordinary or eight targeted labels gave independent compressed maxima of 0.626 and 0.372 eV/Å respectively. Pair-change RMSE was 0.268 and 0.171. The ordinary additions helped on this fresh set despite worsening the development maximum. Some frozen alternatives achieved lower maxima than the preselected primary. These observations do not change the selected fit. Further model changes require independent confirmation.

## Reproduce the comparisons locally

Run these commands from the workspace root. The self-contained [report](report.html) has selectors for dataset, seed, error measure and pair type. Replaying the stored predictions and timing ratios needs only Python and NumPy.

```bash
python research/hybrid_v2/mg_campaign/replay.py
python research/hybrid_v2/mg_campaign/dashboard.py
```

The [manifest](evidence/manifest.json) covers the compact evidence. [Development results](evidence/fits/results.json), [frozen models](evidence/freeze.json), [independent results](evidence/independent.json), [paired analysis](evidence/evaluation/analysis.json) and [training decomposition](evidence/attribution.json) retain the controls. The independent labels are evaluation-only. No frozen project holdout was opened. All model bundles and paired geometries use the opt-in research layout.

For a CPU inference example in the configured research environment, load a training geometry without a label. This uses the original dense reference calculator and requires the same dependencies as the earlier module comparison.

```bash
export PYTHONPATH="$PWD/src:$PWD/research:$PWD/research/molten_salt:$PWD/runs/latent/lib"
OMP_NUM_THREADS=1 .venv/bin/python - <<'PY'
import json
from pathlib import Path
from hybrid_v2.ms8.plan import atoms
from hybrid_v2.revisit.model import ModularHybrid

base = Path("research/hybrid_v2/mg_campaign/evidence")
primary = json.loads((base / "freeze.json").read_text())["primary"]
a = atoms(json.loads((base / "training.json").read_text())["rows"][0])
a.info.clear()
a.calc = ModularHybrid(base / "fits" / primary / "4.json")
print(a.get_potential_energy(), a.get_forces().shape)
PY
```

The full run is local under `runs/hybrid_v2/mg-campaign-001`. QE scratch, pseudopotentials, model dependencies, the original 256-frame archive, the previous corner labels, compiled objects and restart files stay on the workstation. [start.sh](start.sh) describes the two Python environments and the original deadline. The launcher is time-bound and will refuse new submissions after the window. For a separate campaign use a fresh run directory, new evaluation seeds and a new protocol. Preserve this evidence and the original selection rules.

## LAMMPS and GPU scaling

Each row uses a tiled training geometry with independent 0.012 Å Gaussian displacements, identical LAMMPS inputs across arms, initial velocities at 1150 K, and 2,000 NVE steps of 1 fs. The machine used an RTX A6000 (physical GPU 1) and LAMMPS 22 July 2025 with an external callback, a full neighbor list and 0.5 Å skin. All arms use CUDA graph replay. The MACE reference is the frozen pretrained MACE-MPA-0 model with cuEquivariance. These timings do not compare DFT accuracy. Each run is one measurement on this workstation, with throughput dependent on hardware, system load, callback and precision.

| MgCl₂ units | Ions | Hybrid FP64 | Mixed | Coarse | MACE FP64 | FP64 speedup | Coarse speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 192 | 9.28 | 8.44 | 8.29 | 30.84 | 3.32× | 3.72× |
| 128 | 384 | 12.45 | 10.02 | 9.48 | 57.77 | 4.64× | 6.09× |
| 256 | 768 | 20.90 | 15.67 | 14.87 | 111.79 | 5.35× | 7.52× |
| 512 | 1,536 | 40.03 | 28.66 | 26.94 | 218.66 | 5.46× | 8.12× |
| 1,024 | 3,072 | 85.89 | 59.17 | 51.64 | 431.69 | 5.03× | 8.36× |

The four time columns are milliseconds per full step. Each speedup divides the FP64 MACE step time by the corresponding hybrid step time. At 3,072 ions the coarse run reached 1.67 ns/day. Peak PyTorch allocations were 1.13 GiB for the coarse run and 4.74 GiB for FP64 MACE. These figures exclude non-PyTorch allocations. Timings include transfers, neighbor updates, integration and per-step thermodynamic logging. Model initialization, CUDA capture, disk checkpoints and independent evaluations are outside timed blocks.

[The timing audit](evidence/scaling/v1/2000steps/audit.json) verified every logged step, summed block times and compared input hashes. The 20 main trajectories all passed the numerical screen. The largest energy excursion was 0.0151 meV/atom and the shortest distance was 1.893 Å. Initial and final force checks for the hybrid were within 4.47 × 10⁻⁷ eV/Å of a separately evaluated finer mesh with rebuilt neighbors.

### FP32 MACE sensitivity

The [additional comparison](MPA32.md) repeats all five full runs with the same weights converted to FP32 for MACE inference. LAMMPS retains double integration. All five completed 2,000 steps and stayed below 0.015 meV/atom peak energy excursion.

| MgCl₂ units | Hybrid coarse, ms | MACE FP32, ms | MACE FP32 time / hybrid time |
|---:|---:|---:|---:|
| 64 | 8.29 | 4.38 | 0.53× |
| 128 | 9.48 | 7.23 | 0.76× |
| 256 | 14.87 | 13.49 | 0.91× |
| 512 | 26.94 | 25.81 | 0.96× |
| 1,024 | 51.64 | 52.36 | 1.01× |

**There is no demonstrated general speed advantage over FP32 MACE.** At 1,024 units the 1.4% difference is small compared with plausible run-to-run variation. The FP32 MACE callback passed its own graph checks. Each size exceeded the strict numerical difference limits relative to FP64 MACE. The largest measured force difference was 7.90 × 10⁻⁵ eV/Å. This is small compared with DFT fitting errors. It does not demonstrate poorer physical accuracy. The all-single hybrid also missed the strict agreement limits.

### What mixed precision changes

- **FP64** solves the variational equations on a 40³ grid per original 32-unit cell with tenth-order interpolation. Projection enforces zero total charge change per species. Fixed iteration counts came from training-only residual measurements. Every step checks the actual residual.
- **Mixed** uses two sets of FP32 updates. The residual is recomputed using FP64 between those updates. The final energy, forces, local terms and convergence test use FP64.
- **Coarse** uses 24³ per original cell for just those inner updates. The final FP64 operator retains the 40³ grid. Of 24³, 28³ and 32³, the smallest grid met the prespecified tenfold residual margin in [the static grid study](evidence/coarse/v1/results.json). The implementation also avoids a redundant FP64 operator evaluation.
- **All-single hybrid** failed the strict numerical checks at every tested size. At 3,072 ions static replay took 11.5 ms but the worst force difference was 6.22 × 10⁻⁵ eV/Å. See [precision checks](evidence/precision/v1/results.json). This variant was excluded from the dynamics comparison.

Static timing excludes graph construction, new neighbor lists and integration. At 3,072 ions the displaced-cell FP64 graph took 58.4 ms in [CUDA validation](evidence/gpucheck/v1/results.json) on GPU 0. The full benchmark used GPU 1. Subtracting those numbers would not isolate the cost of neighbor handling.

The [post-freeze replay](evidence/coarse/v1/numerics.json) compared the coarse solver with the saved dense predictions on all 24 independent geometries without loading their DFT labels. The worst force difference was 4.42 × 10⁻⁷ eV/Å. Pair-direction finite differences agreed within 6.57 × 10⁻⁸ eV/Å. A rigid translation changed an atomic force by at most 6.82 × 10⁻⁷ eV/Å. The maximum projected residual was 8.49 × 10⁻¹².

## Liquid structure after the static test

For the [exploratory continuations](LIQUID.md), the preselected hybrid and MACE-MPA-0 started from the same terminal positions and momenta for each seed. Each FP64 LAMMPS NVT continuation used 1 fs steps for 12 ps. We excluded the first 2 ps and examined two 5 ps blocks. All six trajectories passed the liquid checks. The mean temperatures were 1147 K and 1152 K respectively.

| Observable | Hybrid | MACE-MPA-0 |
|---|---:|---:|
| Mean Mg coordination within 3.15 Å | 4.340 | 4.311 |
| Fraction of Cl bridging at least two Mg | 0.970 | 0.979 |
| Mg–Cl RDF peak bin center, Å | 2.385 | 2.385 |
| Mg–Mg RDF peak bin center, Å | 4.097 | 4.097 |
| Cl–Cl RDF peak bin center, Å | 3.608 | 3.730 |

The [paired block results](evidence/liquid/summary.json) show a one-bin shift for Cl–Cl and a small positive difference in coordination on each of the three seeds. The Mg displacement differences changed sign by seed. These 96-ion trajectories are too short to infer transport coefficients or experimental accuracy. No changes to the model followed the independent pilot.

## C++ neighbor packing

[neighbors.cpp](neighbors.cpp) copies the existing LAMMPS full neighbor list through its public C API. It checks local ownership, ghost translations, bounds, capacity and atom ID order. [The adapter](neighbor_adapter.py) targets a single MPI rank, contiguous IDs, orthorhombic periodic cells and 32-bit LAMMPS tags. It does not change the cutoff, skin, pair ordering or energy expression. The compiled shared library stays in the run directory. The C++ source and its build metadata are retained.

The CPU comparison rebuilt neighbor lists from 20 saved restarts at each size. All 100 matched Python exactly, including periodic shifts and padding. An intentionally undersized output buffer was rejected. To measure the whole-step effect on the coarse solver, the [paired experiment](native_run.py) alternated 100-step blocks in Python, C++, C++, Python order for ten cycles per size. Each implementation timed 2,000 steps on a shared 4,000-step path. All ten paired cycles at every size favored the C++ adapter. These are consecutive blocks, not independent replicas.

| MgCl₂ units | Python ms/step | C++ ms/step | Python ms/rebuild | C++ ms/rebuild |
|---:|---:|---:|---:|---:|
| 64 | 8.15 | 7.93 | 2.98 | 0.39 |
| 128 | 9.57 | 9.15 | 5.14 | 0.60 |
| 256 | 14.81 | 13.96 | 10.43 | 1.05 |
| 512 | 26.84 | 24.93 | 21.79 | 1.85 |
| 1,024 | 52.02 | 47.36 | 49.23 | 3.31 |

Per-rebuild times here include transfers. At 3,072 ions there were 200 Python and 197 native list rebuilds. Whole-step time fell by 8.95%. This experiment changes the packing layer only. The main MACE comparison used the same Python adapter for both models.

A separate [FP32 MACE check](sidecar/native_mpa.py) used the same 3,072-ion input, GPU, block order and 4,000-step duration. Python packing gave 52.36 ms/step and C++ gave 47.53 ms/step. All ten cycles favored the C++ adapter. The [FP32 MACE record](evidence/native/v1/mpa32-1024/result.json) has a peak energy deviation of 0.01022 meV/atom, minimum separation 1.893 Å and both precision checks. With C++ transfer the hybrid at 47.36 ms and FP32 MACE at 47.53 ms are effectively tied. The 0.34% difference is too small to support a speed ranking.

## Extended 3,072-ion replay

The [20 ps NVE replay](evidence/extended/v1/result.json) used the same initial condition and coarse inner solver as the original 2 ps trajectory. GPU 0 yielded to other work at step 8,900. GPU 1 resumed the [saved state](evidence/extended/v1/handoff.json) at that boundary. The per-step audit checked the continuity of logged thermodynamics across the handoff. This is a duration extension with a replicated initial structure. Its timing is excluded from the hardware comparisons.

- Peak energy deviation was 0.00547 meV/atom. The final change was +0.00141 meV/atom.
- Minimum separation was 1.886 Å. Mean temperature in this constant-energy trajectory was 1077.5 K after initialization at 1150 K. The NVE trajectory has no thermostat.
- All 20,000 steps completed. [Additional audits](evidence/supplement.json) cover this path, native packing and MACE FP32. The test cannot establish phase behavior, long-time transport or reliability in new thermodynamic states.

## Execution notes

The first FP32 MACE report attempted to serialize a NumPy boolean. The failed output is preserved in the run directory. The writer was corrected and the arm was rerun from scratch. The standalone packing check was renamed to keep it separate from collection of CPU unit tests. Some GPU 0 jobs yielded to other work. The first MACE sampling shard ran on GPU 1. All paired liquid continuations ran on GPU 0 after a queued relocation was cancelled. All five-size performance comparisons ran on GPU 1. The results are local research evidence and do not change framework defaults.

## Verification paths

1. Open `report.html` directly in a browser. The charts use local data embedded in the page. No server, account, GPU or internet access is required.
2. With Python 3.9 or later and NumPy, run `python replay.py` in the extracted study folder. It checks the evidence hashes, recomputes errors for the 16 fits, verifies the paired timing data and checks the trajectory summaries. Run `python dashboard.py` to rebuild the interactive report from the JSON. These commands also work without the original run directory.
3. In the complete research workspace with the environment in the earlier example, run the following command to reconstruct every paired prediction from the coefficients and atomic positions. This check uses the original unshared FP64 CPU solver. It does not need the live QE worker directories.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m hybrid_v2.mg_campaign.verify_frozen --workers 4
```

The local reconstruction covered 16 × 16 development predictions using excluded folds and 16 × 24 independent predictions using full fits. Maximum absolute energy discrepancy was 1.46 × 10⁻¹¹ eV per cell. Maximum force-vector discrepancy was 1.74 × 10⁻¹⁴ eV/Å. See [reconstruction details](verification.json). The same calculations replayed in the local P7 worktree. Timings vary by system.

### Where to look in the source

| Question | Files |
|---|---|
| What was frozen and when? | [plan](plan.py), [fit](fit.py), [checks](checks.py), [independent frames](prepare.py) |
| How were labels admitted? | [worker](label.py), [audit and metrics](observables.py), [independent comparison](evaluate.py) |
| What did the extra examples change? | [component decomposition](attribution.py), [force paths](paths.py), [paired diagnostics](analysis.py) |
| How does the solver work? | [CPU mesh](mesh.py), [CUDA stencil](mesh_cuda.py), [FP32 refinement](precision.py), [coarse inner operator](coarse.py) |
| How were the comparisons timed? | [callback](engine.py), [full steps](scale.py), [mixed](mixed.py), [FP32 MACE](mpa32.py), [packing](native_run.py) |
| Which checks used no new DFT? | [liquid continuations](liquid_probe.py), [structure](structure.py), [long replay](extended.py), [solver replay](numerics.py) |
| Which evidence is machine-readable? | [audit](audit_scale.py), [additional audits](extras.py), [local packaging](package.py), [NumPy replay](replay.py) |

The package contains study sources, small model bundles, geometries, label arrays, hashes, predictions, timing records, liquid summaries and the offline report. The full parent framework and third-party engines are required for new simulations. No binary engine, pretrained MACE weights, QE pseudopotential or complete scratch directory is redistributed.
