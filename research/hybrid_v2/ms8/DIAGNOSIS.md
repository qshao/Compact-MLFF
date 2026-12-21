# MS8 · Why the same targeted additions gave different outcomes

December 21, 2026. This is a post-hoc analysis of the [prospective comparison](../MS8_PROSPECTIVE.md). Three development melts per salt each supply two ordinary and two matched stress frames. The six pairs per salt are clustered by melt. They cannot establish an optimal hyperparameter or production performance. The original primary comparisons both failed. Final holdouts remain sealed.

## NaCl

Both model families have the same 702 fitted geometry features. They differ in the fixed short-range core and the strength of ridge regularization. Crossing those choices isolates the interaction in this small sample. The table reports the largest stressed atomic vector error in eV/Å.

| Core | Ridge | Baseline | Ordinary +8 | Targeted +8 |
|---|---:|---:|---:|---:|
| Automated | 0.001 | 0.20627 | 0.20464 | 0.24053 |
| Automated | 0.0001 | 0.18761 | 0.19295 | 0.15486 |
| Prior | 0.001 | 0.56940 | 0.57473 | 0.50171 |
| Prior | 0.0001 | 0.47352 | 0.47653 | 0.39056 |

The primary automated fit reduced force component RMSE on the targeted additions themselves from 0.04449 to 0.04151. On the independent 7802 melt at 17.5 ps, its largest stressed error rose from 0.20627 to 0.24053 on Na atom 38 (zero-based), one of the two ions compressed to 2.00 Å. Removing either 1.92 Å training example alone gave 0.22523 or 0.22773. Removing both gave 0.20308. Removing both Na–Cl examples instead gave 0.24354. With the prior core and weaker ridge, removing the two Na–Cl examples erased the observed improvement (0.39056 to 0.47470). These deletions change the batch size and diagnose influence only. They do not justify discarding difficult frames.

Holding the ridge diagonal at its baseline scale still gave 0.24422 for the primary targeted fit. Weakening the penalty with the automated core reversed the overall outcome, but one Na–Na probe on melt 7803 still worsened from 0.1139 to 0.1465. The maximum also shifted between probes. Keep per-contact metrics and validate settings on grouped training folds before any fresh confirmation.

## MgCl₂

Across six outer-shell perturbations, the RMS magnitude of the DFT central Mg force change was 0.07089 eV/Å. The automated baseline response error was 0.02077 eV/Å, about 29% of that signal. This ratio compares two RMS quantities, not individual fractional errors. The fixed terms alone gave 0.05138 eV/Å response error. Adding the fitted local contribution reduced that error. These are model components, not separately observed physical forces.

The targeted refit changed predictions by 0.000429 eV/Å RMS, with cosine 0.035 against the needed correction over the 18 response components. Ordinary additions moved them by 0.000304 with cosine 0.114. Endpoint errors were 0.020764 and 0.020742 respectively. Neither update substantially corrected the response. This comparison cannot distinguish a representation limit from a loss that gives too little weight to the response or a small, redundant batch.

## Information and checks

Compute half the change in log determinant of the regularized energy/force normal matrix with the baseline ridge diagonal held fixed. Also compute the fractional reduction in the trace of the inverse normal matrix projected onto the stressed force Jacobians for NaCl or the paired Mg response Jacobians. This geometry-only variance proxy assumes a linear model with the training weights and does not measure calibrated uncertainty. Actual refits use the usual recomputed diagonal unless marked fixed.

| Salt at ridge 0.001 | Ordinary information | Targeted information | Ordinary projected reduction | Targeted projected reduction |
|---|---:|---:|---:|---:|
| NaCl | 8.57 | 22.30 | 1.53% | 35.66% |
| MgCl₂ | 8.50 | 8.53 | 2.75% | 2.95% |

Greater coverage can coexist with greater errors. The MgCl₂ batches provide similar information. All original endpoint, aggregate RMSE, maximum and energy checks reproduced before interpretation. Leave-one-melt-out deletions here remove only the added frames from that melt, retaining the original 256. Mg pairs remain intact.

## Next evaluation

1. Retain energy, component force RMSE, atomic vector P95/P99 and worst errors by melt, species and contact. Inspect the signed force along the compressed pair and changes along short displacement scans. Check force continuity and consistency with energy differences.
2. Compare vector force changes at matched sites under perturbations. Use the existing Mg pairs to test a response-difference loss against the standard objective inside training folds, with identical data and features. Report both absolute errors and RMS reference signal. Keep current evaluation labels out of fitting and selection.
3. Check NVE drift at multiple time steps, minimum distances, pressure and stress if reference data are available. Compare species-resolved radial distribution functions, coordination populations and diffusion over independent trajectories with appropriate references and uncertainty. A stable trajectory alone cannot establish correct liquid properties. These tests are proposed, not completed here.

## Reproduction

Use the [workstation environment](README.md) and the completed prospective records. Run the commands below from the root. The preparation step builds local arrays from verified labels and evaluator outputs. Analysis uses only the training blocks in the normal equations. Evaluation Jacobians and errors enter the diagnostics after fitting. Existing records must remain consistent with their hashes.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for salt in nacl mgcl2; do
  .venv/bin/python -m hybrid_v2.ms8.information prepare "$salt"
  .venv/bin/python -m hybrid_v2.ms8.information analyze "$salt"
done
.venv/bin/python -m hybrid_v2.ms8.response
```

See the original [NaCl results](evidence/nacl-results.json) and [MgCl₂ results](evidence/mgcl2-results.json), the diagnostic [NaCl fits](evidence/nacl.json) and [MgCl₂ fits](evidence/mgcl2.json), and the [response decomposition](evidence/response.json). All units of force are eV/Å.
