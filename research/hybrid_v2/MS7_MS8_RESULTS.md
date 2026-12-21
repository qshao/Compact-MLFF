# MS7 robustness and MS8 selection experiments

December 21, 2026 · [Roadmap](../molten_salt/MS7-MS12.md) · [Previous whole-melt audit](SELECTION_RESULTS.md) · [Machine-readable results](refinement/summary.json)

## MS7 decision

Carry a NaCl local model with a quarter-strength exponential core and 702 coefficients into further research. Keep the original core and three dipole iterations for MgCl₂ as the control. The same change in repulsion hurt MgCl₂. Neither model has independent clearance. No new DFT runs, final holdouts or production changes were needed.

### Controlled comparison

For each of 18 NaCl and 13 MgCl₂ melts remove the entire group, including perturbations. Refit on the remaining training groups with the same normalized ridge penalty of 0.0001. Offsets and column scales use only the fit subset. This common penalty isolates the interventions and gives a different baseline from the earlier nested ridge selection. The tail fit gives four times the usual weight to all three components of atoms in the largest 5% of training residual norms, then refits once. Each core multiplier changes both energy and forces before refitting. All variants use 702 coefficients except the 372 control.

Ordinary RMSE is the square root of equally weighted melt mean squared component errors. P95 and maxima pool atomic vector errors. Units are eV/Å. Stress includes all non-original frames, including NaCl distortions and Mg outer-shell partners.

| Salt and fit | Ordinary RMSE | P95 | Worst ordinary | Worst stress |
|---|---:|---:|---:|---:|
| NaCl 372 | 0.05699 | 0.14675 | 2.7215 | 2.8521 |
| NaCl 702 | 0.05331 | 0.13956 | 2.4197 | 2.6082 |
| NaCl tail | 0.05788 | 0.16113 | 2.0033 | 2.1416 |
| NaCl core ×0.25 | 0.03604 | 0.10214 | 0.3861 | 0.6711 |
| NaCl core ×0.10 | 0.03549 | 0.10084 | 0.4424 | 0.7458 |
| NaCl core removed | 0.03583 | 0.10170 | 0.4803 | 0.7979 |
| MgCl₂ 372 | 0.06390 | 0.19673 | 0.4766 | 1.1430 |
| MgCl₂ 702 | 0.05218 | 0.15832 | 0.4654 | 0.8792 |
| MgCl₂ tail | 0.05290 | 0.15892 | 0.4096 | 0.8301 |
| MgCl₂ core ×0.25 | 0.05856 | 0.17513 | 0.9850 | 1.9601 |
| MgCl₂ core ×0.10 | 0.06179 | 0.18385 | 1.1850 | 2.5174 |
| MgCl₂ core removed | 0.06421 | 0.19005 | 1.3185 | 2.8893 |

The NaCl improvement held in all 18 melts. The original model's worst site in melt 7602 had an unlike neighbor at 2.080 Å versus a same-frame, same-species median of 2.547 Å for other sites. In 12 of 18 melts, the worst site's nearest-training-environment distance ranked above the 90th percentile within its frame and species using the original geometry descriptor. That count fell to nine after the core change. These are associations within a selected pool. A strong fixed exponential can force the fitted basis to cancel large forces at short distances. The controlled refits support this explanation without uniquely establishing it.

### Coverage at equal counts

Hold out each melt, then either drop all stress examples in the remaining data or keep them and drop the same number of randomly sampled ordinary frames. With the quarter core, ordinary-only training gave 0.03597 ordinary RMSE and maxima of 5.580 and 6.223 on the two held compressed parent groups. Retaining stress examples gave 0.03603–0.03606 ordinary RMSE and respective maxima of 0.539–0.576 and 0.673–0.678 across three draws. The swap includes challenge examples as well as compressions. Only two held training parents have compression paths.

### Numerical checks and limits

On a previously examined development melt, the refitted quarter-core NaCl model gave RMSE 0.03197 eV/Å, maximum 0.12144 eV/Å, energy RMSE 0.698 meV/atom and maximum 0.430 eV/Å on the separate compression path. MgCl₂ gave 0.05373, 0.21889 and 0.836 respectively on ordinary and perturbed development frames combined. Its central response error on two pairs was 0.01643 eV/Å. Across the training folds the original Mg response error was 0.02232 eV/Å. Tail weighting reduced that only to 0.02228. Even its 0.8301 stress maximum exceeds the 0.8 engineering limit.

For the proposed fits, directional errors were below 1e-8 eV/Å and symmetric derivative errors crossing 5.8 Å were below 6e-7 eV/Å. The largest component change across the 0.00002 Å crossing was below 0.0002 eV/Å. On one ordinary frame per training melt we moved the nearest pair of each species combination to 1.92, 1.82, 1.70 and 1.55 Å. At 1.55 Å the minimum separating forces were +1.684 eV/Å for quarter-core NaCl and +10.414 for original MgCl₂. Reject the tenth-core candidate because Na–Na reached −2.467 eV/Å. These finite probes cannot establish continuous repulsion at all distances, physical accuracy at extreme compression or MD stability. The zero-core fit is a diagnostic only.

## MS8 retrospective comparison

Use the same three whole-melt blocks, three initial draws per block and 32 initial labels as the pilot. Keep Mg pairs intact and count them as two labels. Each round adds eight labels. Aggregate nine scores with equal weight. The three draws share test blocks. Results are exploratory because the model choices reflect earlier training-pool evidence.

The archived-order control balances melt counts and follows the original acquisition rank within each melt after the common start. It cannot recreate acquisition from the entire unlabeled trajectory. The available pool already reflects the original time windows and selection. The physics score adds committee maximum and P95 spread, nearest-neighbor predictions of grouped residual risk, projected information gain and novelty in distance and approximate formal-field descriptors. Mg adds central response spread and the magnitude of the outer-shell field change. The minimum-image field is a ranking proxy. The cost variant divides summed ranks by median recorded seconds of five nearby acquired units. The 32-dimensional projection approximates the full force information matrix.

The cost comparison truncates each ordered path at the longest affordable prefix under 5,400 s for NaCl or 9,900 s for MgCl₂, counting the start and both partners. These limits approximate 50 historical labels. Timings are successful archived QE jobs before tuning. They exclude any unrecorded failure costs, candidate generation and refitting. Running costs of the revised QE settings require prospective measurement. Only acquired costs enter selection. Realized costs determine the retrospective stopping point.

### Results and decision

Below, each number is the mean over nine matched block and seed comparisons. Maximum means the mean of the individual test maxima. These are small-budget fits on the regular expansion pool, separate from the full-data MS7 comparison. For revised NaCl, reacquire all label-dependent paths with the quarter-strength model.

| Acquisition | NaCl ×0.25 RMSE at 64 | NaCl mean max | NaCl capped RMSE | MgCl₂ RMSE at 64 | MgCl₂ mean max | MgCl₂ capped RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.04055 | 1.055 | 0.04572 | 0.05782 | 1.355 | 0.06496 |
| Archived order | 0.03696 | 0.393 | 0.03782 | 0.05733 | 1.253 | 0.06269 |
| Geometry | 0.03700 | 0.365 | 0.03782 | 0.05667 | 1.234 | 0.05918 |
| Committee uncertainty | 0.03691 | 0.386 | 0.03746 | 0.05476 | 0.590 | 0.05608 |
| Pilot combined | 0.03697 | 0.357 | 0.03743 | 0.05582 | 0.950 | 0.05711 |
| Physics | 0.03692 | 0.373 | 0.03746 | 0.05541 | 0.826 | 0.05942 |
| Physics with predicted cost | 0.03699 | 0.403 | 0.03784 | 0.05513 | 0.737 | 0.05709 |

For NaCl the core change matters more than small differences among informed selection methods. Keep the archived order as a control and take the pilot combined selector forward for comparison under limited time. It beat archived order in all nine capped RMSE comparisons, but only two of nine at 64 labels. Preserve explicit stress coverage. The ordinary expansion replay has no designed compression paths.

For MgCl₂ prioritize uncertainty while keeping paired field perturbations. At 64 labels it beat both random and archived order on force RMSE in all nine comparisons. Its paired response RMSE was 0.02351 versus 0.02344 for random and 0.02404 for archived order. Treat response as unresolved. Do not make cost weighting the default. Its effect changes by salt and metric.

Before spending a new DFT budget, define independent stress and response criteria and test the chosen rules against fresh trajectory pools. Keep the original and revised models distinct. These retrospective results do not establish transfer, energy conservation in MD, or a speed advantage.

### Reproduction and research fits

Use the environment and Jacobians in the [curve reproduction guide](curves/README.md), the original local training plans and timing receipts, and the completed MS8 pilot. All commands run from the framework root. The archive contains [NaCl](refinement/nacl.json) and [MgCl₂](refinement/mgcl2.json) parameters. Use `hybrid_v2.research_candidate.reference(name, atoms)` for CPU energy in eV and forces in eV/Å with periodic ASE atoms. This correctness evaluator recomputes the core and is unsuitable for benchmarking inference.

```bash
python -m hybrid_v2.robustness
python -m hybrid_v2.coverage_control
python -m hybrid_v2.robust_checks nacl
python -c 'from hybrid_v2.robust_checks import run; run("mgcl2","base")'
python -m hybrid_v2.research_candidate --export
python -m hybrid_v2.refine nacl
python -m hybrid_v2.refine mgcl2
python -m hybrid_v2.revised_replay
python -m hybrid_v2.refine_summary
python -m pytest -q research/hybrid_v2
```

On the workstation, [start_refine.sh](start_refine.sh) and [start_revised.sh](start_revised.sh) launch persistent CPU replays. Run the revised study only after NaCl refinement is complete. Local outputs live in runs/hybrid_v2/ms7-robust-001 and runs/hybrid_v2/ms8-refine-001. The [equal-budget records](refinement/coverage.json) include dropped indices and worst-site measurements. Summary aggregation checks all 27 paired result file hashes. Keep immutable records separate when changing code or inputs.
