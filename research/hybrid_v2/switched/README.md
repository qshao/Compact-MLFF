# Geometry-based refinement and short-contact tests for MgCl₂

The [fixed compression model](../experts/README.md) missed a separating-force constraint in one unseen Mg–Mg environment. We tested a short-range core, sparse local features and stronger constraints on the shape of the energy curve. All experiments reuse 256 configurations in 128 pairs from 13 training melts. Four whole-melt folds keep every held melt out of offset fitting, weight fitting and contact constraints. The same archive informed the design. These results are exploratory. Independent confirmation and final labels remain sealed.

## Changes to the model

The [kernel](../../../src/compact_mlff/physics/switched.py) adds 40 max(2.1 − r, 0)⁴ eV per unordered Mg–Mg or Cl–Cl pair with distance in Å. It vanishes smoothly through the third derivative. The existing exponential cores, 702 local features, dipole damping through 2.65 Å, and dense coupled charge and dipole solver remain. Each variant is refitted.

- **Guarded** retains nine Mg–Cl exponential and coordination features through 2.65 Å.
- **Short** tapers these features from 2.05 to 2.38 Å. Each eligible pair is evaluated once. Across training geometries 70.6% of atoms touch an eligible pair.
- **Adaptive** adds 32 angular features at centers selected by close unlike neighbors or unusual coordination. A smooth union combines switches for 2.02–2.22 Å contacts and absolute coordination deviations of 1–2 from 5 for Mg and 2.5 for Cl. The code gathers only the edges of active centers for higher moments. Mean active fraction is 26.9% and mean weight is 4.79%.
- **Dense** evaluates the same angular features at every center.

The switches use current geometry alone. The energy gradient includes switch derivatives. Only the additional short-range and angular features are sparse. All models still incur the global solve. Stationary derivatives support first spatial derivatives only.

## Force ordering

The original contact loss required a separating force of at least 0.25 eV/Å at 1.55, 1.70 and 1.82 Å. All four variants passed all 117 unseen sign checks. Yet on melt 9209 at 1.55 Å the adaptive model's fitted radial features contributed −58.88 eV/Å, leaving only +2.46 after all terms. At 1.75 Å those features contributed +29.13 and the total was +62.22. The force weakened under further compression. See the [term decomposition](evidence/terms.json). The remainder includes electrostatics and stationary response.

The [ordered refit](ordered.py) keeps the 1.82 Å bound and requires a gain of at least 0.25 eV/Å between successive compressions. It uses exactly the same probes. This is a shape prior on total signed force along a specified path. It does not guarantee monotonicity between points or imply a DFT force magnitude.

| Variant | Sign-only max | Ordered max | Ordered RMSE | Ordered P95 | Ordered response | Unseen order margin misses |
|---|---:|---:|---:|---:|---:|---:|
| Guarded | 0.69200 | 0.55623 | 0.04696 | 0.14002 | 0.01556 | 1 |
| Short | 0.72580 | 0.55215 | 0.04692 | 0.13988 | 0.01559 | 1 |
| Adaptive | 0.72463 | 0.55116 | 0.04692 | 0.14011 | 0.01563 | 1 |
| Dense | 0.78005 | 0.61076 | 0.04612 | 0.13756 | 0.01534 | 0 |

Forces use eV/Å. RMSE uses components, max and P95 use atomic norms, and response uses the change in central Mg force. The three margin misses were positive increments smaller than 0.25. Every variant cleared the original energy and force point limits. See the [sign-only fits](evidence/results.json) and [ordered fits](evidence/ordered/results.json).

## DFT response and synthetic probes

The [DFT pairs](evidence/response.json) move surrounding ions by up to 0.15 Å with the central Mg fixed. RMS reference changes are 1.032 eV per 96-atom cell, 0.51463 eV/Å per atomic force vector and 0.08846 eV/Å at the center. The ordered adaptive errors are 0.02592 eV per cell, 0.02225 eV/Å and 0.01563 eV/Å respectively. The short model has the smallest worst atomic force-change error of 0.14564 eV/Å. The adaptive model reaches 0.16438 and dense reaches 0.18639. These are different quantities from absolute force errors.

Each [scan](scan.py) moves the closest pair of each type symmetrically at fixed midpoint. Grid spacing is 0.05 Å from 1.45 through 2.10 Å. The signed force is half the difference of the projected pair forces. We check the 1.45–1.80 Å compressed range separately. At 1.55, 1.70, 1.80 and 1.95 Å we also move the nearest third ion to the first endpoint by ±0.01 Å along their joining line, leaving the pair fixed. The change in total cell energy includes work on that ion. These synthetic configurations have no DFT labels. The four initial parents include known difficult melts. The expanded ordered scan covers one parent per melt using the corresponding excluded-fold model.

### Expanded results

Each ordered variant has 39 paths, 546 grid points and 312 neighbor perturbations. All signed forces stayed positive from 1.45 to 1.80 Å. The table counts paths where the force weakened on at least one compression step in that range. See the [summary](evidence/summary.json) and [raw ordered grid](evidence/ordered/expanded.json).

| Variant | Mg–Mg | Mg–Cl | Cl–Cl | Largest neighbor-induced pair force change (eV/Å) |
|---|---:|---:|---:|---:|
| Guarded | 1 | 10 | 0 | 0.263 |
| Short | 1 | 1 | 0 | 0.284 |
| Adaptive | 1 | 1 | 0 | 0.288 |
| Dense | 0 | 0 | 0 | 0.341 |

The four initial Mg–Mg paths missed the small reversal on melt 9208. In the adaptive variant the force fell by 0.034 eV/Å going from 1.80 to 1.75 Å. The larger Mg–Cl reversal on melt 9210 was 2.228 eV/Å going from 1.50 to 1.45 Å. The dense model has the strongest shape evidence on this grid and the lowest average force error. The adaptive model has the smallest worst absolute error. These findings depend on the chosen grid, directions and parent geometries.

Cl–Cl reaches roughly 31,400 eV/Å at 1.45 Å. Monotone repulsion alone cannot establish that such an extreme force is accurate or safe at a fixed integration step. An overlap this severe is far outside the regime sampled in the MD checks.

### Sensitivity at fixed distance

The largest observed environment response was on melt 9212 with Mg atoms 27 and 51 at 1.55 Å. Moving neighbor 82 by 0.01 Å changed the dense model's projected force by up to 0.341 eV/Å from 63.45 eV/Å. The corresponding cell energy change was 0.2375 eV. That ion already experienced a projected force of 23.02 eV/Å, so first-order work alone accounts for about 0.230 eV.

The [step-size replay](evidence/ordered/sensitivity.json) reduced the neighbor displacement from 0.02 to 0.0001 Å. The dense model's central difference for the pair force slope converged from −33.063 to −32.981 eV/Å². The error between the energy derivative and the negative projected neighbor force fell from 0.0636 to 0.0000016 eV/Å. This is consistent with a steep, smooth prediction on that line. The four limiting slopes span −25.63 to −32.98 eV/Å². DFT comparisons would be needed to establish which response is accurate.

## Numerical and performance checks

[Single-thread CPU timing](evidence/timing.json) uses nine identical 96-ion frames in randomized model order after warmup, with other CPU jobs active. Medians in ms for the original compression, guarded, short, adaptive and dense models were 545, 580, 562, 606 and 580. These measurements used the sign-only fits. They show no end-to-end speed benefit from the angular gate. The global solve and original local basis remain. Runtime results matched cached design predictions and the directional derivative errors stayed below 7 × 10⁻⁷ eV/Å.

The [ordered time-step check](evidence/ordered/dynamics.json) used a single 1150 K velocity initialization for 200 fs. The adaptive model recorded 282 changes of active status over each trajectory. Halving the time step from 1 to 0.5 fs reduced its peak total energy deviation from 0.01513 to 0.00379 meV/atom.

The [1 ps NVE runs](evidence/dynamics.json) used the original compression model and four sign-only variants. All completed 1,000 steps at 1 fs with peak energy deviations at most 0.0254 meV/atom. The shortest distance was 1.965 Å. Angular terms ran on 23.54% of ions on average in the adaptive trajectory. These tests did not reach the most severe synthetic overlaps. Long-duration, independent and larger-cell validation remain open.

Keep the current defaults. Use ordered dense as the reference for contact behavior and ordered short as the simpler candidate for further development. The next discriminating test is a small DFT set at fixed pair distance with displaced neighbors in the most sensitive physically accessible environments. Include symmetric displacements and measure both changes in force and energy.

[Reproduction, ASE usage and integrity checks](REPRODUCE.md)
