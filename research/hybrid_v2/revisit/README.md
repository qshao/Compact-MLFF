# Reassessing the MgCl₂ modules

This development study compares 11 combinations of the [Mg–Cl radial model](../radial/README.md), like-ion terms, higher angular moments and repulsion constraints. It also tests a shared reciprocal electrostatic solver with identical fitted weights. The 256 earlier frames and 16 [DFT perturbations](../perturb/README.md) are all training-archive data. Whole melts stay outside their own fits. Repeated use of these four folds informed the design, so independent confirmation and frozen final data remain sealed.

## Findings

**Keep the Mg–Cl environment model as the control.** For the next independent validation, test the Cl–Cl extension with a stronger Mg–Mg force-order constraint (cl_margin). It improves the maximum archive error from 0.524 to 0.506 eV/Å and clears all original contact checks. The control retains a small advantage on the worst Mg–Cl perturbation. The Cl–Cl extension with angular terms (cl_angular) has the lowest archive RMSE but higher probe errors and latency.

All errors below are in eV/Å. RMSE is over components. Maximum is over atomic error norms. Archive covers the 256 earlier configurations and probes cover the 16 newer ones. Misses count excluded constraints below the original 0.25 eV/Å margin. Reversals count paths where compressing a pair weakened its signed separating force at any sampled step from 1.80 down to 1.45 Å.

| Fit | Archive RMSE | Archive max | Probe RMSE | Probe max | Misses | Reversals |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.04702 | 0.524 | 0.04895 | 0.283 | 2 | 1 |
| angular_control | 0.04623 | 0.572 | 0.04986 | 0.408 | 0 | 0 |
| cores | 0.04731 | 1.042 | 0.05020 | 0.370 | 2 | 8 |
| mg | 0.04757 | 1.251 | 0.05290 | 0.545 | 1 | 2 |
| cl | 0.04698 | 0.510 | 0.04888 | 0.285 | 2 | 1 |
| cl_margin | 0.04698 | 0.506 | 0.04892 | 0.285 | 0 | 0 |
| cl_angular | 0.04620 | 0.561 | 0.04981 | 0.408 | 0 | 0 |
| both | 0.04750 | 1.220 | 0.05241 | 0.525 | 1 | 2 |
| anchored | 0.04749 | 1.217 | 0.05237 | 0.522 | 1 | 2 |
| distance | 0.04750 | 1.228 | 0.05316 | 0.538 | 1 | 2 |
| angular | 0.04696 | 1.447 | 0.05511 | 0.639 | 1 | 2 |

[Fold results](evidence/results.json) · [Contact summary](evidence/summary.json) · [Worst atoms and coverage](evidence/diagnosis.json)

### What changed

The [symmetric like-ion basis](../../../src/compact_mlff/physics/like_repulsion.py) uses nine nonnegative coefficients per enabled pair type. Each truncated cubic has low–low, mixed and high–high coordination weights symmetric in its endpoints. Each endpoint counts only unlike neighbors. At fixed environment the term is convex and repulsive. The full many-body force requires independent shape checks.

- The control refits the Mg–Cl exponential amplitude and its 12 environment coefficients. The original like-ion guards remain. The cores variant refits all three exponential amplitudes without adding like-ion splines.
- mg, cl and both add like-ion splines and refit the corresponding exponential amplitudes with a 0.05 floor. The anchored variant keeps the Mg–Mg exponential amplitude at one. The distance variant replaces the Mg–Cl environment correction with three distance-only coefficients.
- Angular variants include 32 higher-moment features on top of the common 702 local features. The cl_margin variant increases the training constraint on the two successive Mg–Mg force increments from 0.25 to 1.25 eV/Å. It keeps the original 0.25 outer bound. All models are evaluated with the same original thresholds.
- The loss uses the earlier unit-weight energy and force differences for the training corners. A preliminary Mg fit produced a coefficient of −1.11 × 10⁻⁸. The revised implementation fixes coefficients on the numerical lower bound at zero, resolves the remaining weights and checks feasibility. The two controls reproduce prior projected forces.

### Where the tests are weak

No original frame reaches the innermost Mg–Mg knot at 2.45 Å. Only 53 of 256 reach 2.90 Å. The Cl–Cl counts are 5 at 2.65 Å and 248 at 3.05 Å. The worst Mg error repeatedly occurs at atom 36 in melt 9209, with a 2.593 Å Mg–Mg distance. This is outside the innermost knot. Sparse coverage and competition with other fitted terms are plausible explanations. These experiments do not isolate their contributions.

The [scan](scan.py) computes exact local directional derivatives for all 11 fits and adds their differences to the prior GPU control force. Global electrostatics and damping are common. The angular control checks the reconstruction against the previous independent GPU scan to 10⁻⁶ eV/Å. Each fit covers 13 melts × 3 pair types × 14 separations. All sampled compressed forces stayed positive. The Cl–Cl force near 1.45 Å fell from about 31,400 eV/Å to about 3,600 in cl_margin. Neither magnitude has a DFT reference at that extreme. An improved shape score is insufficient for deployment.

## Electrostatics

The [fixed-cell plan](../../../src/compact_mlff/physics/shared_ewald.py) reuses charge structure factors from the induced-response solve for the common reciprocal vectors. Conjugate modes are counted once with the appropriate weight. Remaining formal modes are evaluated explicitly. It caches the grid, Gaussian weights, species projection and dipole factors. It rebuilds the plan when the cell or species sequence changes. Geometry-dependent phases, the response matrix and stationary variables are recomputed every step. The Cholesky solve, physical cutoffs, Gaussian widths and FP64 precision are unchanged. Stress and second derivatives are outside this calculator's scope.

The [GPU comparison](evidence/timing.json) used one RTX A6000, 16 unlabeled 96-ion frames, two passes, two warmup calls per pass and randomized method order. Timings include CPU neighbor construction, transfers and forces. The median speedup across models was 1.15×. cl_margin took 88.9 ms versus 99.5 ms with the original solver. The control took 84.8 ms versus 98.5 ms. CPU and GPU tests compare the same physical model. No large-cell scaling conclusion follows.

The synchronized GPU calls gave identical reported total energies and a maximum force component difference of 1.78 × 10⁻¹⁴ eV/Å. This checks numerical agreement on the measured inputs.

### Dynamics and interpretation

[GPU replay](evidence/verify.json) reproduced all 11 excluded-melt comparisons. Five full-training calculators completed 200 fs of velocity Verlet with 1 fs steps and the same 1150 K initialization. Peak energy deviations stayed below 0.0156 meV/atom. Median step times were 73.6 ms for control, 82.5 ms for cl_margin and 96.7 ms for cl_angular. These paths stayed above 2.04 Å. They are short numerical checks.

The stronger margin changed some excluded-fold fits. With all training melts included, the cl and cl_margin coefficients agree within 2.2 × 10⁻¹¹. They produced the same reported peak drift. Treat these as two training policies yielding effectively the same full-data model in this experiment.

## Reproduction

Use the [radial study environment and local caches](../radial/README.md) including the earlier 13-melt contact scans. The calculators take periodic neutral MgCl₂ ASE Atoms. Set device="cpu" for the CPU path. For the optional fused Mg–Cl component use device="cuda" and fused=True. The like-ion features use PyTorch.

```python
from hybrid_v2.revisit.model import ModularHybrid

atoms.calc = ModularHybrid(
    "research/hybrid_v2/revisit/evidence/model-cl_margin.json",
    device="cuda",
    shared=True,
)
forces = atoms.get_forces()
```

On the workstation run the following services from the repository root in order. Wait for each service to finish before starting dependent stages. The timing and verification jobs use one GPU. Scan and diagnosis run on CPU. The archive and logs are in runs/hybrid_v2/revisit-001 with final analysis in comparison.

```bash
bash research/hybrid_v2/revisit/start.sh design
bash research/hybrid_v2/revisit/start.sh fit
bash research/hybrid_v2/revisit/start.sh bench 1
bash research/hybrid_v2/revisit/start.sh scan
bash research/hybrid_v2/revisit/start.sh diagnose
bash research/hybrid_v2/revisit/start.sh verify 1
.venv/bin/python -m hybrid_v2.revisit.report
.venv/bin/python -m pytest -q research/hybrid_v2/revisit
```

The [manifest](evidence/manifest.json) covers the local evidence package including all fold and all-training models. All results are opt-in. Defaults are unchanged.
