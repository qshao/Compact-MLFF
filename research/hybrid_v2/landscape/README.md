# Paired force response and potential-energy landscape

December 21, 2026. Development diagnostics only. The [MS8 diagnosis](../ms8/DIAGNOSIS.md) motivated two separate checks. One revisits the frozen automated baseline predictions on the 24 existing development frames. The other tests loss changes entirely within the original MgCl₂ training set. No new QE calls, qualification labels or final holdouts entered either calculation.

## What the frozen models reproduce

For a displacement Δx, use its length L and unit vector u in the full Cartesian coordinate space, with minimum-image differences at fixed cell. The directional stiffness is −u·ΔF/L in eV/Å². This secant averages the curvature along a finite path. It does not reconstruct the Hessian or resolve every intermediate point. Central response is the three-component force change at a stationary Mg site when the outer shell moves.

| RMS error divided by DFT RMS signal | NaCl | MgCl₂ |
|---|---:|---:|
| All-atom force change | 4.76% | 4.99% |
| Directional stiffness | 4.60% | 0.81% |
| Central Mg force change | Inapplicable | 29.31% |

The [six pairs per salt](signals.json) span three starts. Each ratio uses aggregate RMS quantities. The Mg center has zero displacement, so its force contributes nothing directly to the stiffness projection. A good stiffness score can coexist with a poor central response. The latter is a test of total force response and does not isolate electronic polarization.

The [screens](screens.json) contain nine predictions per path and centered energy derivative checks at each end and the midpoint using a 10⁻⁵ Å step. The maximum absolute discrepancies were 4.04 × 10⁻⁹ eV/Å for NaCl and 4.93 × 10⁻⁸ eV/Å for MgCl₂. These check internal consistency. DFT labels exist only at the endpoints. No global smoothness guarantee follows.

| Salt | 1 fs peak energy excursion | 0.5 fs peak energy excursion | Minimum distance |
|---|---:|---:|---:|
| NaCl | 0.00950 meV/atom | 0.00238 meV/atom | 2.122 Å |
| MgCl₂ | 0.00891 meV/atom | 0.00223 meV/atom | 2.068 Å |

Each timestep uses the same initial state and momenta within a salt, 40 fs of velocity Verlet dynamics, and the original 2 meV/atom and 1.4 Å limits. These are short numerical screens of the automated baseline models using direct reciprocal electrostatics for MgCl₂. The new loss variants have no MD qualification.

## Paired loss study

Use all 128 MgCl₂ training pairs in four folds grouped by the 13 source melts. Keep both partners together. Hold the earlier three-iteration model settings fixed (702 features, ridge 10⁻⁴, decay 7, unit core amplitudes). Fit weights and energy bias using only the training folds, enforcing the 0.25 eV/Å separating-force floor on their contact probes. The loss augments the original force and centered energy equations with squared central response errors and squared stiffness errors. Ridge scaling uses the augmented design. Weights are exploratory. No tuning on the development pairs.

| Response weight | Stiffness weight (Å²) | Force RMSE | Worst atom | Mg response RMSE | Stiffness RMSE | Folds improving response |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.05309 | 0.87436 | 0.022312 | 0.03811 | — |
| 32 | 0 | 0.05308 | 0.87306 | 0.022282 | 0.03787 | 4/4 |
| 256 | 0 | 0.05326 | 0.86565 | 0.022282 | 0.03697 | 2/4 |
| 0 | 32 | 0.05355 | 0.85971 | 0.022129 | 0.03756 | 3/4 |
| 32 | 32 | 0.05353 | 0.85817 | 0.022110 | 0.03732 | 3/4 |

Force units are eV/Å. Stiffness units are eV/Å². The [fold results](loss.json) include energy, force-component RMSE, vector P75/P95/P99, maximum error and independent gate statuses. All five pass the energy, force RMSE and P95 limits. All exceed the 0.8 eV/Å maximum on the fold containing melts 9203, 9207 and 9211. The combined loss improves response by 0.91% and stiffness by 2.07% but increases force RMSE by 0.82%. Keep defaults unchanged. Prioritize a controlled comparison of the electrostatic response representation at fixed training data before expanding the label budget.

## Use the library

* [paired_fit](../../../src/compact_mlff/physics/paired.py) takes alternating training parents and partners. Use energy-first design arrays of shape (2P, 1+3N, features), corresponding residual targets after subtracting fixed terms, group IDs, one site per pair and displacement arrays of shape (P,N,3). See [trial.py](trial.py). Optional stress fitting takes a six-component ASE Voigt design, matching residual targets and positive weight. It was tested on synthetic equations. Supply reference stress and strain derivatives explicitly.
* [landscape](../../../src/compact_mlff/evaluation/landscape.py) takes predicted minus reference force arrays and paired displacements. [liquid_profile](../../../src/compact_mlff/evaluation/liquid.py) computes partial RDFs, coordination populations and center-of-mass-corrected single-origin MSD. Snapshots must be close enough for unambiguous minimum-image tracking. Diagnostic cutoffs were 3.5 Å for NaCl and 3.15 Å for MgCl₂.
* Use mechanical_errors with matching tensile-positive Voigt tensors. All 24 evaluation records lack stress targets. Pressure accuracy remains unverified. The short profiles cannot establish equilibrium RDFs, diffusion, conductivity or viscosity. Longer independent trajectories and reference data are needed. Use check_limits with explicit nonnegative upper bounds. Missing values cannot pass. No universal thresholds were assumed for response, stiffness or transport.

## Reproduce on this workstation

Use the [MS8 environment](../ms8/README.md), original archives, frozen models and completed reciprocal correction cache. The CPU screen launcher uses persistent user units and disk checkpoints. Submit it only if the units are absent. Once both screen.json files exist, assemble the report.

```bash
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
export COMPACT_MLFF_ROOT="$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m hybrid_v2.landscape.trial
bash research/hybrid_v2/landscape/start.sh
# After both scans and NVE screens finish
.venv/bin/python -m hybrid_v2.landscape.assemble
.venv/bin/python -m pytest -q research/hybrid_v2/landscape
```

Evidence and checkpoints are in runs/hybrid_v2/landscape-001. The three JSON files here are copies of the assembled evidence.
