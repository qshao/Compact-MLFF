# Bulk water development test · 64 molecules

The [campaign](SCIENCE.md) selected a 37-coefficient radial model and returned DEVELOPMENT_MATCH. It passed the declared energy, force, numerical and short-trajectory checks. This study has no independent confirmation and does not qualify a water potential for production.

## Inputs and outcome

The archive contained 16 pool frames from four trajectories and four validation frames from two other trajectories. Every frame contained 64 water molecules and 192 atoms in a periodic 12.4173 Å cube. The original PBE reference used Quantum ESPRESSO, PAW, Γ point and 75/600 Ry cutoffs. The experiment used six training anchors followed by two batches of two and four validation frames. All 14 label debits came from the archive. No new DFT or GPU calls were made.

| Validation trajectory | Energy RMSE (meV/atom) | Force RMSE (meV/Å) | Worst component (meV/Å) |
|---|---:|---:|---:|
| A | 1.34 | 206.55 | 997.68 |
| B | 2.77 | 204.69 | 953.60 |
| Declared limit | 5 | 300 | 2000 |

The eight-function radial baseline had 760.39 meV/Å pool out-of-fold force RMSE. Increasing the radial width to 12 gave 206.53. The quadratic density fit gave 191.68 using 73 coefficients. The controller selected the smallest passing candidate. These cross-validation errors describe the pool. The table uses separate development frames. All four outer group comparisons favored the selected procedure over the baseline. With four groups the paired comparison remains inconclusive. Only three training-group counts were available for the learning curve. The workflow withheld a forecast.

## Physical limits

Two NVE runs started from separate validation groups with 300 K initial velocities. Each lasted 100 steps of 0.25 fs. The maximum excursion of total energy was 0.0694 and 0.0411 meV/atom. Mean sampled instantaneous pressures were 0.670 and 0.513 GPa including kinetic stress. These values warrant further study. They are short nonequilibrium diagnostics at a fixed density of 1.000 g/mL. The input cell fixes the density. Neither equilibrium pressure, diffusion nor converged radial distributions can be inferred.

The archive supplied no stress labels. The stress check compared analytical model stress with derivatives of the same model energy. Separate fixtures exercise auxiliary stress and dipole supervision. Both water trajectories represent one thermodynamic state. Refitting without either system tests source transfer at that state only. Four new unlabeled structures were retained from 16 proposals. No final holdout labels were used.
