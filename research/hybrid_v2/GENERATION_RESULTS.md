# Does local environment selection help?

[Protocol](GENERATION.md) • [Unlabeled candidates](generation/candidates.extxyz) • [Selection](generation/selection.json) • [Coverage](generation/coverage.json) • [Fits](generation/freeze.json) • [Development metrics](generation/results.json)

**Keep local selection as a candidate for MgCl₂. Retain the global control for LiCl.** The two analyses below answer different questions. No newly generated geometry was fitted or labeled.

## Retrospective label efficiency

Reusing the original training labels, we tested two selection rules with four parents per targeted composition. MgCl₂ has eight labels because both members of each pair stay together. The pooled mixture has 24 labels including 16 common support frames. Force RMSE uses components. P95 and maximum use atomic vectors. Each entry shows whole-frame → local-site selection in eV/Å.

| Development melt | RMSE | P95 | Maximum |
|---|---|---|---|
| KCl | 0.0615 → 0.0609 | 0.173 → 0.171 | 0.222 → 0.221 |
| 25% LiCl | 0.0947 → 0.0955 | 0.306 → 0.307 | 0.382 → 0.430 |
| 75% LiCl | 0.1255 → 0.1194 | 0.382 → 0.357 | 0.570 → 0.614 |
| LiCl | 0.1289 → 0.1297 | 0.336 → 0.361 | 0.675 → 0.693 |
| MgCl₂ | 0.1189 → 0.1066 | 0.335 → 0.318 | 0.923 → 0.441 |

At 75% LiCl the same parents were picked. Changes there reflect the pure LiCl contribution to the pooled fit. In MgCl₂ only one parent pair changed, from 13.85 to 14.95 ps. The central paired response error rose from 0.0262 to 0.0281 eV/Å. A [post hoc enumeration](generation/sensitivity.json) of all nine balanced Mg choices with fixed anchors ranked the original local choice first in force RMSE and maximum, but eighth in paired response. The whole-frame choice ranked eighth, seventh and sixth respectively. No subset was reselected. Two development pairs cannot establish generality. The full eight-parent Mg fit still has lower component error (0.10235 eV/Å). Neither meets 0.10.

## Prospective geometry pool

From 200 screened training snapshots per melt, each method added four natural frames beyond the eight labeled parents. Three picks overlapped across methods, leaving 21 distinct natural structures. The 12 local picks also have bounded compression variants. Keep parent groups intact. Compressions are exploratory stress cases and the Mg candidates do not yet include outer-shell partners. The generated file contains no energies or forces.

On 200 development snapshots per melt, local picks reduced the P95 nearest-site distance versus whole-frame picks in five of seven species comparisons. The largest changes in maximum distance were pure LiCl chloride (2.595 → 1.823) and Mg (1.430 → 1.389). Mean distances increased slightly in five comparisons. This dimensionless diagnostic uses the same descriptor as the selector and cannot predict force gains on its own.

Next compare coverage of both first-shell geometry and outer-shell field changes on fresh independent melts. Reserve paired Mg perturbations in the labeling budget. Keep the pure LiCl control until a new strategy improves its tails.

## Reproduction

Use the [pilot environment](README.md#reproduction). The tests verify packaged candidates and re-score fits without raw trajectories. Regeneration additionally requires the local MS3/MS4 screened training and development trajectory archives and original training selection records. Outputs under runs/hybrid_v2/generation are immutable.

```bash
python -m pytest -q research/hybrid_v2
python -m hybrid_v2.generate
python -m hybrid_v2.generation_fit
python -m hybrid_v2.generation_sensitivity
```
