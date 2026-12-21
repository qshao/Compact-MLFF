# Which limits accuracy, model size or training coverage?

**Both matter.** More expressive angular features bought a larger reduction in routine error than doubling the final training set. In NaCl, adding just six compressed examples prevented attractive forces at short range. MgCl₂ remained sensitive to how polarization was represented. These results apply to the studied liquid states.

[Protocol](CURVE_PROTOCOL.md) · [All 102 fits](curves/curves.csv) · [Reproduction and training data](curves/README.md) · [Additional checks](curves/checks.json)

![Development error for each fixed geometry model against training size](curves/learning-curves.png)

## Choices made using training folds

All tables use eV/Å for forces. Force RMSE is per Cartesian component. P95 and worst error use atomic vector norms. Energy RMSE is in meV/atom. The chart holds each model family fixed. The table follows the grouped training choice at each budget. Both salts switched from 372 to 702 coefficients at 128 configurations. NaCl selected local interactions plus the original core. MgCl₂ selected formal PME and three induction iterations.

| Salt | Frames | Train melts | Train RMSE | Grouped RMSE | Development RMSE | P95 | Worst | Energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NaCl | 32 | 3 | 0.0672 | 0.0903 | 0.0529 | 0.144 | 0.400 | 1.51 |
| NaCl | 64 | 18 | 0.0656 | 0.0740 | 0.0526 | 0.141 | 0.390 | 1.35 |
| NaCl | 128 | 18 | 0.0517 | 0.0662 | 0.0426 | 0.122 | 0.275 | 0.72 |
| NaCl | 256 | 18 | 0.0542 | 0.0582 | 0.0417 | 0.114 | 0.252 | 0.83 |
| MgCl₂ | 32 | 9 | 0.0652 | 0.0787 | 0.0771 | 0.238 | 0.357 | 2.19 |
| MgCl₂ | 64 | 13 | 0.0627 | 0.0700 | 0.0709 | 0.213 | 0.370 | 0.96 |
| MgCl₂ | 128 | 13 | 0.0498 | 0.0536 | 0.0547 | 0.173 | 0.275 | 0.53 |
| MgCl₂ | 256 | 13 | 0.0506 | 0.0528 | 0.0538 | 0.170 | 0.250 | 0.65 |

Both selected 256-frame models pass the original static development gates. NaCl clears the tighter 0.05 target on its eight development frames. Its grouped training estimate remains above target. The training distribution includes harder contacts and different state points, so a lower development RMSE does not establish accuracy across all states. MgCl₂ has four development frames from just two paired parents. Neither model has independent qualification.

## Controlled comparisons

**Geometry.** At 256 frames, increasing the angular basis from 372 to 702 coefficients lowered routine NaCl RMSE from 0.04559 to 0.04165 (8.6%) and MgCl₂ from 0.06621 to 0.05380 (18.7%). The extension adds a shifted set of five shells with the original angular orders. It explores a specific linear representation. It cannot establish a universal capacity ceiling. For NaCl the original angular model retained lower maximum compression error (0.283 versus 0.435).

**Training size.** With the expanded basis, increasing from 128 to 256 labels cut development RMSE by 2.3% for NaCl and 1.7% for MgCl₂. Energy errors increased slightly. At 128 labels, concentrating new examples in fewer starts gave 0.04465 versus 0.04263 for NaCl (9 versus 18 melts) and 0.05495 versus 0.05471 for MgCl₂ (7 versus 13). This single comparison also changes the time distribution within starts. No uncertainty estimate follows from it.

**Contacts.** The 32-frame selected NaCl fit had a routine RMSE of 0.0529 but a compression maximum of 6.36 and attractive forces on all three probes. The 64-frame prefix includes all six compressed training examples. Its compression maximum fell to 0.289. More directly, the two 250-frame sets share 244 frames. The contact set replaces six ordinary labels with six shortened Na–Na contacts. The post hoc check held the expanded basis and normalized ridge of 0.0001 fixed, refitting offsets and coefficients on each training set.

| Added six labels | Routine RMSE | Worst compression error | Separating force at 1.92 Å |
|---|---:|---:|---:|
| Ordinary | 0.04050 | 4.385 | −0.265 |
| Compressed | 0.04170 | 0.431 | +3.557 |

QE gives +3.803 eV/Å at 1.92 Å. The contact set cut the worst error by 90% while increasing routine error by 3%. With separately tuned ridge, the same contrast gave 4.385 versus 0.339. This single path was previously examined in MS2. Require a fresh contact scan before relying on the result.

**Polarization.** At 256 frames with the expanded basis, MgCl₂ RMSE was 0.1058 for local, 0.1602 for formal PME, 0.0711 for independent dipoles and 0.0538 for three iterations. The three-iteration model reduced central response error from 0.0347 for formal PME to 0.0165. Mg component RMSE was 0.0675 versus 0.0454 for chloride. The original angular model still had a slightly smaller paired response error (0.0149). A comparison on two pairs cannot resolve such a small difference.

## Decision

Keep the compressed training examples and retain both angular models as controls. Test Mg coordination and polarization on new melts before buying a larger generic DFT batch. Measure full-step cost, force smoothness and stability for the new coefficients before deployment. Directional finite differences on five training frames per salt agreed within 2 × 10⁻⁸ eV/Å. These checks do not establish MD stability. No sealed labels, new DFT calculations or GPU workloads were used in this analysis.

[Whole-melt selection audit](SELECTION_RESULTS.md) qualifies the original development results. The expanded NaCl model exceeded 0.05 eV/Å when averaged over all sampled conditions.
