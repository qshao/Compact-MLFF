# NaCl screening results · 2026-12-19

**Decision.** The 48-label GPU pilot passed. Among the compact fits, training-melt cross-validation selected the local model. The periodic electrostatic variants did not win this comparison. The frozen pretrained model has lower force errors on the independent development melt. Absolute energy errors here refer to RMSE in relative energies per atom, with any energy origin fitted only to training data.

## MS1 · reference data

The four 64-atom MACE-MPA-0 trajectories contributed 717 training candidates, including 117 deliberately distorted structures, and 200 validation candidates. The first selection took 24 ordinary frames. The second brought training to 40, including two distortions. A fixed time grid provided eight independent validation frames. For the teacher comparison, the two distorted frames lack stored teacher outputs and are omitted from the training offset and teacher metrics. All 40 contribute to compact fitting. [Selection and cost](evidence/ms1-data.json) and [dataset manifest](evidence/nacl/dataset.json).

Changing from 68/480 to 85/600 Ry moved the difference between the two liquid energies by 0.548 meV/atom. Changing from Γ to 2 × 2 × 2 gave 0.00106 eV/Å component RMS and 0.00443 eV/Å maximum vector change. All passed [the numerical gate](evidence/ms1-reference.json). The 48 accepted single-GPU jobs used 83.85 GPU-minutes in aggregate, with median 104.0 seconds per label and a range of 89.6–117.9 seconds. Three convergence comparators added 31.48 GPU-minutes. One unsuccessful initial attempt had a corrupted force line from interleaved stderr. It was excluded. Runtime diagnostics on stderr persisted after separation. Independent XML reads confirmed all 51 final energies and forces within 6.8 × 10⁻⁸ eV and 1.3 × 10⁻⁷ eV/Å respectively. Parser agreement cannot verify the functional or the fixed-occupation approximation.

On unselected training configurations, the P95 distance to the nearest selected configuration fell from 1.285 to 1.238 in standardized geometry space and from 1.142 to 1.091 in the frozen invariant feature space. Final rank correlation was 0.297. The largest feature gaps include distorted frames and the hot expanded branch. The next sampling comparison should use a matched budget of ordinary and rare configurations before inferring a gain from targeting those gaps.

## MS2 · eight-frame validation

Energy is in meV/atom. Force RMSE is component-wise in eV/Å. Percentiles and maxima use atomic vector norms in eV/Å. [Full species metrics](evidence/nacl/validation.json) include Na and Cl separately.

| Model | Energy | Force RMSE | P75 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Frozen MACE-MPA-0 | 2.062 | 0.0407 | 0.0825 | 0.1150 | 0.1345 | 0.1533 |
| Local | 1.501 | 0.0525 | 0.1024 | 0.1391 | 0.2861 | 0.3944 |
| Formal PME | 1.839 | 0.0562 | 0.1097 | 0.1518 | 0.2250 | 0.3246 |
| Adaptive PME | 1.839 | 0.0562 | 0.1097 | 0.1518 | 0.2250 | 0.3246 |
| Adaptive PME + dispersion | 1.590 | 0.0528 | 0.1015 | 0.1487 | 0.2206 | 0.3302 |

The adaptive arm selected zero charge response. The dispersion arm reduced the maximum error relative to the local model but had higher training-group cross-validation loss. The local model reached Na and Cl component RMSE of 0.0528 and 0.0523 eV/Å. The largest [derivative discrepancy](evidence/nacl/freeze.json) was 6.7 × 10⁻⁷ eV/Å. Over a fixed 500 fs NVE training-start probe, the peak excursion was 0.0018, 0.0072 and 0.0280 meV/atom at [0.5, 1 and 2 fs](evidence/nacl/timestep.json).

## Matched development runs

Single RTX A6000, GPU 0, FP64, 1 fs steps, 10 warmup steps followed by 2,000 timed steps. Wall time includes LAMMPS integration, full neighbor handling, callbacks and transfers. Initial cells tile a nominal development frame. Identical initial-data hashes were verified for each model pair. Timings include the first timed block, which had unusually high overhead for the 64-atom MACE run. [Raw teacher blocks](evidence/teacher-md.json) and [matched results](evidence/ms2-md.json) include median block times in the latter.

| Atoms | Local ms/step | MACE ms/step | Speed ratio | Local ns/day | Peak sampled local excursion, meV/atom |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.121 | 19.808 | 17.67 | 77.07 | 0.0098 |
| 128 | 1.382 | 22.946 | 16.60 | 62.51 | 0.0059 |
| 256 | 1.929 | 41.265 | 21.39 | 44.78 | 0.0060 |
| 512 | 3.118 | 78.412 | 25.15 | 27.71 | 0.0023 |
| 1,024 | 5.738 | 156.174 | 27.22 | 15.06 | 0.0025 |

At 1,024 atoms the closest recorded approach was 1.672 Å, inside the 1.4 Å safety limit's allowed range but substantially shorter than the training melt minima. Investigate those environments before long production runs. The short [partial RDF diagnostics](evidence/nacl/rdf.json) give Na–Cl coordination at 3.5 Å of 4.054 for the local model and 4.081 for the frozen teacher at this size. These short, tiled starts cannot establish equilibrium structure, transport or transfer to another salt.

## Reproduce the example

From the framework root with ASE 3.29.0, NumPy 1.26.4, PyTorch 2.5.1 and torch-pme 0.6.0 available, run the following CPU example.

```bash
python research/molten_salt/nacl_package.py
```

The [loader](nacl_package.py) verifies the bundled files and implementation hash, predicts the first training configuration and checks its reference prediction. The [manifest](evidence/nacl/manifest.json) records the split and units. Checkpoints and input examples are for neutral orthorhombic molten NaCl near the sampled state points. The demonstration uses an energy offset suitable only for its original reference recipe. No final confirmation labels enter this package.

## Independent confirmation

The original frozen local checkpoint passed [the separate 7499 confirmation](evidence/confirmation.json) at the nominal state. Four predetermined times gave energy RMSE 1.586 meV/atom, force-component RMSE 0.0614 eV/Å, atomic P75 0.0930, P95 0.1751, P99 0.3936 and maximum 0.5141 eV/Å. All met the original screening thresholds. The tail worsened relative to development validation. Four frames from one new trajectory provide limited evidence. This confirmation is closed to future model selection. A revised model requires another independent test.

## Additional warning on short Na–Na contacts

**Do not deploy this checkpoint for production MD.** Following the 1.672 Å minimum, a [training-only compression scan](close_scan.py) moved both atoms symmetrically in the closest like- and unlike-species pairs. Two of three Na–Na paths showed negative projected force at 1.82–1.96 Å, including a local dip in energy on compression. [Raw curves](evidence/ms2-pair-scan.json) contain distance in Å, energy relative to the original cell in eV and projected relative force in eV/Å. These are many-body paths. The species of the transient 1.672 Å approach was not logged. The initial unlike-ion contact screen missed this behavior. Preserve the original fit and the independent test. Use new diagnostics for any proposed revision.

### Reference check and equal-count ablation

The [six supplemental QE calculations](evidence/ms2-stress.json) confirmed that the dip was unphysical. At 1.92 Å, both training paths had predicted projections near −1.30 eV/Å versus +3.96 and +3.62 eV/Å from QE. Retain this failure alongside the original accuracy and timing results.

The [equal-count comparison](evidence/ms2-budget.json) started from the same 34 ordinary and distorted training configurations. Adding six short-contact labels in place of six ordinary labels recovered repulsion on a third path from the development melt. Both fits were fixed before acquiring the third path's reference forces. No 7499 label entered this comparison.

| Na–Na separation | Ordinary fit | Targeted fit | QE |
|---|---:|---:|---:|
| 2.10 Å | 0.079 | 2.362 | 2.519 |
| 1.92 Å | −1.570 | 3.734 | 3.803 |
| 1.82 Å | −0.256 | 4.702 | 4.969 |

All entries are projected relative forces in eV/Å. Peak atomic error across the three diagnostics fell from 5.42 to 0.33 eV/Å. Routine development component RMSE increased from 0.0525 to 0.0569 eV/Å and maximum vector error increased from 0.394 to 0.425 eV/Å. This is evidence of a coverage gap and a tradeoff. The targeted checkpoint lacks fresh independent confirmation and long-run safety testing.
