# Hybrid V2 • Which physical terms earn their cost?

[Start with the installed MgCl₂ calculator](../../docs/v1/IONIC.md) · [Targeted Mg–Mg study](mg_campaign/README.md)

This retrospective NaCl pilot tests how physical terms interact with training coverage. The starting point is the [MS2 linear invariant model](../molten_salt/ion_model.py). Every configuration uses its existing exponential core. Each optional term contributes to one scalar energy. Forces include derivatives through the coordination-dependent charge when enabled.

## First experiment

Cross the following settings in [pilot.py](pilot.py) for 24 fits.

- Use 42 radial coefficients or 372 radial and angular coefficients through angular order two.
- Keep the original core alone or add a Na–Na pair contribution of 0.5 exp[5(2 − r)] eV for distances r in Å, multiplied by a quintic switch from 2.00 to 2.55 Å. The term and two derivatives vanish at cutoff. Its parameters are exploratory choices informed by the earlier NaCl failure. It cannot enforce repulsion of the combined potential.
- Omit electrostatics, use formal charges with PME, or add a mean-centered coordination response to the formal charges. Training can select zero response.
- Use the same 34 frames plus six ordinary frames or six compressed frames from two training parents. Each fit sees 40 configurations. This changes the relative weight of the melts as well as contact coverage.

Three training melts (7401–7403) supply leave-one-melt-out folds for ridge, response and module selection. The score averages component force MSE plus 16 times per-atom energy MSE across folds. The intercept uses only fit data. [Frozen weights and choices](freeze.json) are written before scoring eight ordinary frames and three compressions of one parent from development melt 7404. The diagnostic distances are 2.10, 1.92 and 1.82 Å. These data were examined in MS2. They cannot serve as a fresh confirmation. No sealed labels or new DFT calls enter this pilot.

## Results

All rows below use the angular basis. Force errors are in eV/Å. RMSE uses components. P95 and maxima use per-atom vector errors. The final column takes the maximum across all atoms and three compressed geometries.

| Six added frames | Extra Na–Na term | Electrostatics | Routine RMSE | Routine P95 | Routine max | Compression max |
|---|---|---|---:|---:|---:|---:|
| Ordinary | Off | Off | 0.0525 | 0.1391 | 0.3944 | 5.415 |
| Ordinary | On | Off | 0.0525 | 0.1392 | 0.3944 | 5.980 |
| Ordinary | Off | Formal | 0.0562 | 0.1518 | 0.3246 | 2.249 |
| Targeted | Off | Off | 0.0569 | 0.1525 | 0.4253 | 0.328 |
| Targeted | On | Off | 0.0580 | 0.1531 | 0.4332 | 0.969 |
| Targeted | Off | Formal | 0.0596 | 0.1661 | 0.3822 | 0.915 |

Training selected angular local with the original core in both sets. At 1.92 Å its separating force changed from −1.570 to +3.735 eV/Å against QE +3.803. The extra repulsive term alone gave −2.134 after refitting. A positive pair term can coexist with unphysical attraction because the fitted residual changes too. The experiment does not isolate which residual features cause the failure.

The targeted radial local fit also reached 0.409 maximum on compression, but its routine RMSE was 0.0998. Angular features helped routine accuracy. Contact coverage mattered more for this specific failure. See [all outcomes](results.json) for energy, species and force tails. The apparent improvement rests on a single development path. Neither the choice of electrostatics nor stability in long dynamics is settled.

## Reproduction

Use the framework environment with ASE, SciPy, PyTorch, torch-pme 0.6.0 and pytest as in the [salt study](../molten_salt/README.md). From the repository root run

```bash
export PYTHONPATH="$PWD/src:$PWD/research:$PWD/research/molten_salt:$PWD/runs/latent/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m hybrid_v2.verify
python -m pytest -q research/hybrid_v2
python -m hybrid_v2.pilot
```

The verifier checks input digests and recomputes headline metrics and all probe forces through the runtime without cached Jacobians. The pilot writes immutable records under `runs/hybrid_v2/nacl-pilot`. It reuses compatible MS2 design caches when available and computes missing ones on CPU. The two contact JSON files retain the QE energies, forces, receipt digests and audit summaries. Geometries are reconstructed from the bundled MS2 parents by the original compression routine. Raw QE scratch files are outside the package.

## Research direction

[FeNNol](https://arxiv.org/abs/2405.01491) already supports modular hybrid potentials. [Byggmästar et al.](https://arxiv.org/abs/1908.07330) used short-range repulsion in a learned potential. [Latent Ewald summation](https://arxiv.org/abs/2408.15165) learns long-range latent variables. Our constrained ionic response differs from general latent Ewald. [MLIP Arena](https://arxiv.org/abs/2509.20630) also evaluates stability beyond average errors.

The publication question is whether a reproducible selection rule can choose the least expensive combination of physical terms and training geometries meeting independent accuracy and stability gates.

1. **HV1–HV3** cover pair repulsion, geometry and neutral ionic response in this pilot. Next, constrain the total predicted force along training-only compression paths and compare against equally budgeted data replacement. Predeclare new parents and temperatures for independent evaluation.
2. **HV4** will test optional induction on MgCl₂ against the [MS4 evidence](../molten_salt/RESULTS.md). Require improvement in absolute force error and acceptable runtime before adoption.
3. **HV5** will test continuous environment-dependent expert weights only if persistent errors cluster by coordination. Differentiate the weights as part of the energy.
4. **HV6** will select on grouped training folds with explicit tail, contact and runtime limits. Preserve a no-qualifying-model outcome. This pilot still uses mean loss. Its radial mode computes unused angular features, so coefficient counts cannot establish a speedup.
5. **HV7** will compare against MACE on fresh water and ionic systems using identical splits, matched precision, LAMMPS full-step timings, drift and structural diagnostics. Water needs a separate chemical basis and reference. No water result, deployment claim or publication decision follows from this pilot.

See the [inorganic replay](SALT_RESULTS.md) for the LiCl–KCl extension and first HV4 MgCl₂ induction comparison.

[Training structure generation](GENERATION_RESULTS.md) compares local-site and whole-frame sampling at equal label budgets and includes an unlabeled candidate bundle.

[256-configuration campaign](TRAIN256.md) documents the new NaCl and MgCl₂ training jobs, restart procedure and expected exports.

[Deferred QE GPU tuning plan](../qe_acceleration/README.md) records the 80-run timing baseline and proposed accuracy checks.

[Training curves and coverage controls](CURVE_RESULTS.md) compare 32–256 configurations, angular features and polarization on NaCl and MgCl₂.

## MS7 and MS8

[Robustness and acquisition results](MS7_MS8_RESULTS.md) include the controlled core and loss study, equal-budget coverage controls, contact and derivative screens, retrospective selection comparison and portable research fits.

## MS7.5 and revised MS8

[Automated model search, constrained refitting and candidate generation](MS75_MS8.md) includes the grouped comparisons, numerical limits, unlabeled candidate batches, and the direct Ewald reference correction for MgCl₂. These are research outputs.

## MS8 prospective comparison

The [fixed-budget protocol](MS8_PROSPECTIVE.md) compares eight targeted additions with eight matched ordinary additions for each salt. Six new melts supply a separate development evaluation. See the [workstation runbook](ms8/README.md) for progress, evidence and restart details.

[MS8 diagnosis](ms8/DIAGNOSIS.md) separates core and regularization effects, checks the influence of added contacts and quantifies the Mg force response.

[Landscape and paired-response study](landscape/README.md) reports grouped MgCl₂ loss comparisons, force and energy consistency scans, two-timestep NVE checks and limitations of the liquid diagnostics.

[Joint charge and dipole response](ionic_response/README.md) compares nine physical representations at fixed loss on the original 128 MgCl₂ pairs and identifies the limiting short contact.

[Adaptive physical response](adaptive/README.md) adds opt-in MgCl₂ ASE calculators with a shared light field and a smooth joint charge and dipole correction on selected ions. See [accuracy, CPU cost and switching checks](adaptive/RESULTS.md).

[Learned refinement budgets](routing/README.md) provides three MgCl₂ ASE calculators, training-only benefit estimation, constrained switch fitting, species controls and short label-free MD checks.

[Neighborhood routing](neighborhood/README.md) compares Mg-centered refinement with the atomwise policy and includes three opt-in calculators, contact diagnostics and short MD screens.

[Physical experts](experts/README.md) compares compression, charge bias, angular coordination and their combination on the same MgCl₂ melts.

[Geometry-based refinement and repulsion](switched/README.md) tests short-range gating, force-order constraints, DFT response, contact sensitivity and CPU MD.

[Contact perturbations and CUDA inference](perturb/README.md) uses 16 new QE configurations to separate radial and neighbor responses and compare point and difference training.

[Constrained radial repulsion](radial/README.md) couples the Mg–Cl core to a positive coordination-dependent cubic basis with an optional fused CUDA kernel.

[Joint module review](revisit/README.md) compares Mg–Mg, Cl–Cl and Mg–Cl features, angular corrections and a shared reciprocal solver across eleven fits.

[Targeted Mg–Mg training and GPU scaling](mg_campaign/README.md) compares matched DFT additions, three independent melts, conservative particle-mesh inference and full LAMMPS runs through 3,072 ions. The [offline report](mg_campaign/report.html) separates ordinary and compressed errors, speed and liquid structure.
