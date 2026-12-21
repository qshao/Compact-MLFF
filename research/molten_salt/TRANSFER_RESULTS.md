# Inorganic composition and response studies

## MS3 · development results

Four 64-atom LiCl–KCl compositions at 1,100 K each supplied eight training geometries and two validation geometries from a second melt. All training and validation trajectories passed the [two-block liquid screen](evidence/liquids.json). The [common PAW recipe](TRANSFER_PROTOCOL.md) passed the [KCl](evidence/kcl-convergence.json) and [LiCl](evidence/licl-convergence.json) checks at 103/480 Ry. The [development package](evidence/ms3/manifest.json) contains the settings, separate splits, controls, pooled parameters and [species tails](evidence/ms3/validation.json).

| Li fraction | Separate force RMSE | Pooled force RMSE | Pooled atomic P95 | Pooled atomic max | Pooled energy RMSE |
|---:|---:|---:|---:|---:|---:|
| 0% | 0.0585 | 0.0605 | 0.1692 | 0.2098 | 2.64 |
| 25% | 0.1288 | 0.0907 | 0.2761 | 0.4139 | 4.18 |
| 75% | 0.1530 | 0.1054 | 0.3191 | 0.4109 | 1.51 |
| 100% | 0.1325 | 0.1256 | 0.3612 | 0.6211 | 4.54 |

Energy errors are in meV/atom. Force RMSE uses components, and P95 and maxima use atomic vector norms in eV/Å. Pooling improved typical forces in both interior development mixtures. Pure KCl was slightly better under the separate fit. The pooled model missed the 0.10 eV/Å criterion at 75% LiCl and pure LiCl. Each validation sample contains just two configurations. No interpolation or deployment claim follows from these four comparisons.

### Blinded interpolation at 50% LiCl

**Decision.** The pooled candidate failed the reserved composition test. The [sealed result](evidence/ms3-blind.json) covers four fixed times from each of two additional melts, 9608 and 9708. Energy RMSE was 2.955 meV/atom. Component force RMSE was 0.1349 eV/Å, with 0.1721 for Li, 0.0917 for K and 0.1317 for Cl. The atomic vector P75, P95, P99 and maximum were 0.203, 0.276, 0.505 and 2.421 eV/Å. Even a passing P95 missed the extreme tail. A future training revision needs a new confirmation partition.

The [frozen-generator analysis](evidence/ms3-motion.json) reports separate starts, half ranges, RDF peak locations and center-of-mass corrected displacements at 1, 2 and 4 ps. At 50% LiCl the mean Li–Cl and K–Cl coordination counts were 3.23 and 4.68 with half ranges of 0.01 and 0.04 in the two starts. At 4 ps, MSD/(6t) gave 5.95 ± 0.69 for Li, 3.82 ± 0.06 for K and 3.18 ± 0.05 for Cl in units of 10⁻⁹ m²/s. Here ± is half the two-start range. These are finite-lag measures on 64-atom generator trajectories. They cannot establish asymptotic diffusion or the transport properties of the rejected compact model.

## MS4 · MgCl₂ response

**Decision.** The polarization terms reduced the paired error, but none satisfied the combined accuracy and CPU cost limits. The three-iteration approximation warrants further investigation. This result does not qualify any candidate for production.

Each 96-atom cell contained 32 Mg and 64 Cl at 1,150 K. The [liquid records](evidence/liquids.json) show training-block mean Mg–Cl coordination of 4.28 and 4.29 with the 3.15 Å definition. The fraction of chlorides with at least two Mg neighbors was about 97–98%. The [reference recipe](evidence/mgcl2-convergence.json) passed at 60/480 Ry and Γ. Eight original training frames and eight outer-shell perturbations form eight groups. Both members were withheld together during parameter selection. Two new parent frames from an independent melt supplied two validation pairs with three- and six-coordinate Mg centers. Only ions beyond 4 Å moved, by at most 0.15 Å. [Development data and fits](evidence/ms4/manifest.json).

| Correction | Energy RMSE, meV/atom | Force RMSE | Atomic P95 | Atomic max | Paired vector RMSE | CPU ms/step |
|---|---:|---:|---:|---:|---:|---:|
| Formal charge | 8.26 | 0.1876 | 0.549 | 0.717 | 0.0382 | 58.1 |
| Adaptive charge | 8.26 | 0.1876 | 0.549 | 0.717 | 0.0382 | 65.6 |
| Field estimate | 2.23 | 0.1109 | 0.336 | 0.428 | 0.0199 | 132.6 |
| Three dipole iterations | 2.32 | 0.1024 | 0.299 | 0.436 | 0.0191 | 185.0 |
| Converged dipoles | 2.32 | 0.1023 | 0.299 | 0.436 | 0.0191 | 311.1 |

All force measures are in eV/Å. Paired vector RMSE measures error in the change of central Mg force. The adaptive fit chose zero response and coincided numerically with the formal-charge control. The decision script used the adaptive timing as the denominator. The three-iteration model reduced paired error by 49.94% at 2.82× CPU cost. The converged model reduced it by 49.94% at 4.74× cost. Both missed the 0.10 force RMSE and 2× cost limits. The field estimate cost 2.02× in this short test, too close to the timing limit for strong conclusions. With only two validation pairs, uncertainty in the gain is substantial.

All five 100-step 1 fs CPU checks stayed below 0.012 meV/atom peak energy excursion with repulsive terminal contact probes. The [mutual run](evidence/nve-mutual.json) reached a maximum residual below 5.4 × 10⁻¹⁰. The [three-step run](evidence/nve-three.json) reached 0.00163. The energy includes fixed ionic charges and induced dipoles. No independent electronic-response target or charge population was established. [Full response metrics](evidence/ms4/validation.json), [solver measurements](evidence/ms4/cost.json) and [gate decision](evidence/ms4/decision.json).
