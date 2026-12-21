# MgCl₂ contact response from new GPU DFT calculations

This exploratory study follows the [repulsion scans](../switched/README.md). We tested whether a small change in the surrounding melt causes a large change in a compressed pair's force and whether explicitly training on those changes improves predictions. The synthetic 1.55 Å Mg–Mg stress test motivated the study. Here we examined shorter-than-typical Mg–Cl contacts sampled from the training archive. This does not validate the extreme Mg–Mg or Cl–Cl extrapolations.

## Experimental design

We selected the shortest Mg–Cl distance by geometry in each of the four original training folds. The four parents belong to melts 9400, 9210, 9207 and 9208. Each 96-ion cell contributes four configurations, crossing two independent displacements.

1. Change the Mg–Cl distance by ±0.035 Å, moving both ions symmetrically.
2. Move the nearest other ion to Mg by ±0.035 Å along its original direction from Mg. This ion was Cl in all four cells.

The four corners separate radial effects, neighboring-ion effects and their interaction. The measured neighbor response is conditional on fixed pair distance. For each edge, the signed pair force is half the difference of the two projected atomic forces. All changes span 0.070 Å. The two edges in one direction share a parent. Only four independent source melts were sampled.

All 16 single points converged in 13 iterations and passed independent energy, force and net-force checks against QE XML. The [reference recipe](evidence/mgcl2-qe.json) uses GPU Quantum ESPRESSO, the existing Mg and Cl PAW datasets, Gamma sampling, 60/480 Ry cutoffs, 10⁻¹⁰ Ry SCF threshold and the previously confirmed david4+minimal setting. Median elapsed time was 166.6 seconds. One run took 406.4 seconds with increased device memory use and unchanged iteration count. The logs do not establish the cause.

## What DFT shows

| Change | Pair force RMS (eV/Å) | Maximum pair force change (eV/Å) | Cell energy change RMS (meV) |
|---|---:|---:|---:|
| Mg–Cl distance | 1.81403 | 2.10024 | 329.65 |
| Neighbor position | 0.06152 | 0.08574 | 28.20 |

The pair responded about 29.5 times more strongly to its own distance change on these paths. The RMS difference between the two neighbor effects at different pair distances was 0.00648 eV/Å. These are finite changes along specific directions. Additional neighbors, collective displacements and a wider range of distances could give different results.

## Training comparison

The original ordered fit uses the [previous constraints](../switched/ordered.py). The additional fit appends the 12 new training corners from the other three folds. The response fit also appends both radial and neighbor differences of energy and all force components with unit weight per edge. Symmetric ±1/√2 copies leave the energy intercept unchanged. All use the existing normalized ridge parameter. Each fit excludes the entire evaluated melt and its parent, including its contact constraints. Reported accuracy uses only excluded-fold predictions. Separate full fits use 272 frames for numerical MD checks. This is a development study with previously inspected melts. Independent confirmation and frozen final labels remain sealed.

## GPU benchmark

The [FP64 calculator](device.py) moves the local model, reciprocal electrostatics, coupled solve and energy gradient to the requested device. ASE constructs the neighbor list on CPU. Synchronized wall times include neighbor construction, transfers and returning both energy and forces. The [paired benchmark](evidence/benchmark.json) used the four original ordered models, identical 16 unlabeled cells on an RTX A6000 and single-thread CPU, three warmup rounds and randomized model order. Maximum CPU–GPU disagreement was below 1.5 × 10⁻¹¹ eV and 2.1 × 10⁻¹⁴ eV/Å.

| Model | CPU median (ms) | CUDA median (ms) | Speedup |
|---|---:|---:|---:|
| Guarded | 531.4 | 74.7 | 7.11× |
| Short | 523.2 | 74.8 | 6.99× |
| Adaptive | 536.2 | 89.6 | 5.98× |
| Dense | 532.9 | 86.6 | 6.16× |

Selective angular evaluation shows no measured end-to-end advantage in this small cell. The timing does not establish large-system scaling or LAMMPS throughput. The first launch rejected the UUID assigned by the device lease. After correcting the check we repeated the benchmark from warmup.

## Held-melt results

Force errors below use eV/Å. Component RMSE and maximum atomic vector error cover all 16 new cells. The radial and neighbor columns show RMSE of the change in signed pair force along each axis. Archive max uses the earlier 256 frames and the same excluded-melt fits. See [scores and individual folds](evidence/results.json).

| Model | Training | Component RMSE | Max | Radial | Neighbor | Archive max |
|---|---|---:|---:|---:|---:|---:|
| Short | Original | 0.04988 | 0.37348 | 0.12808 | 0.00141 | 0.55215 |
| Short | Additional | 0.04995 | 0.37298 | 0.13451 | 0.00151 | 0.53816 |
| Short | Response | 0.04991 | 0.37444 | 0.13126 | 0.00150 | 0.53711 |
| Adaptive | Original | 0.04992 | 0.43893 | 0.14770 | 0.00182 | 0.55116 |
| Adaptive | Additional | 0.04983 | 0.41654 | 0.14890 | 0.00190 | 0.52762 |
| Adaptive | Response | 0.04972 | 0.40761 | 0.14303 | 0.00188 | 0.52624 |
| Dense | Original | 0.05216 | 0.65427 | 0.21676 | 0.00068 | 0.61076 |
| Dense | Additional | 0.05074 | 0.48125 | 0.16670 | 0.00070 | 0.57558 |
| Dense | Response | 0.05034 | 0.43826 | 0.15021 | 0.00072 | 0.57426 |

The dense model gained most from ordinary additions. The response objective reduced its radial error a further 9.9% relative to the additional fit. Against the original model, the radial RMSE fell from 0.4271 to 0.2764 on the melt 9207 probe and increased on each other melt. That one geometry drives the pooled improvement. Neighbor-change RMSE was already small and increased slightly in each refit compared with its original. The original short model retained the lowest pooled radial error.

The additional data primarily constrain the steep radial dependence of the Mg–Cl interaction in this experiment. The four probes alone cannot determine whether a different angular basis, a better gate or a broader sample of neighbor perturbations would improve transfer.

### Repulsion after refitting

All nine fits gave positive separating forces on the [117 excluded-melt contact probes](evidence/contacts.json). Only dense passed every 0.25 eV/Å ordering margin for all three training procedures. On melt 9208 the response fits of short and adaptive showed small Mg–Mg reversals between 1.82 and 1.70 Å. The signed force weakened by approximately 0.0096 and 0.0010 eV/Å, respectively. These predictions stay strongly repulsive. The test measures shape at three sampled distances and provides no reference magnitude.

### GPU replay and MD

The [CUDA replay](evidence/gpu-replay.json) reproduced all nine held-melt comparisons from the CPU design matrices and verified the pair projections. Each of the six new all-training fits completed 200 steps of ASE velocity Verlet with 1 fs steps, the same 1150 K initialization and no reference labels. Peak energy deviation stayed below 0.0154 meV/atom. Short, adaptive and dense response fits took 85.3, 100.6 and 94.1 ms per step respectively (medians, excluding logging and distance diagnostics). Adaptive evaluated extra angular terms on 24.3% of ions on average. These short numerical screens do not establish long-term stability.

Keep the original short model as the speed reference and dense as the repulsion reference. The response objective helped the dense model primarily on one difficult melt. Before changing defaults, test matched ordinary and compressed environments from additional independent melts and check Mg–Mg and Cl–Cl responses separately.

[Reproduction and inference](REPRODUCE.md) · [Signed slopes](evidence/slopes.json) · [Manifest](evidence/manifest.json)
