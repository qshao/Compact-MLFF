# Training on difficult atoms and high-force geometries

Large prediction errors and large reference forces carry different information. A model may learn a strong restoring force accurately, yet make a large error on an atom with weak net force. These experiments separate two interventions while holding the [48,213-parameter model](HYBRID.md), training split, epochs and optimizer schedule fixed.

## Loss

For each training box, let aᵢ be the squared Euclidean force error for atom i divided by three. The energy error e is expressed per atom. The [loss](force_loss.py) is

```
L = 16 e² + (1 − w) mean(a) + w mean(largest k values of a)
k = ceil(fraction × number of atoms)
```

A zero weight preserves the original loss. We tested w = 0.10 and fraction = 0.05. In 192 atoms the ten largest residuals receive about 3.13 times the weight of other atoms. The top group is recomputed on every update. Ranking complete vectors ensures rotation invariance. Exact ties at the selection boundary can yield different valid subgradients. The top-k statistic appears only in the training loss, leaving inference and the differentiability of predicted energies unchanged.

## Geometry curriculum

The [sampler](force_curriculum.py) uses existing reference forces and geometries only. It performs no additional quantum calculations.

1. Score each training frame by the RMS of the ten largest reference force magnitudes. The 75th percentile of the 1,270 scores is 12.518 eV/Å. The 318 frames at or above that threshold form the priority pool. The same threshold splits validation into 50 high-force boxes and 108 others for reporting only.
2. Describe the local environments of those atoms with smooth radial histograms for H–H, H–O, O–H and O–O edges. The center species comes first. Use a 4 Å cutoff and 17 radial centers. Include all atoms tied at the selection boundary for these descriptors.
3. Within the pool, divide each descriptor's distance to its eighth nearest neighbor by the median distance and clip the ratio to [0.5, 2]. This gives rarer geometries a bounded preference. No trial errors or validation labels enter the selection.
4. In each of 15 targeted epochs, draw 1,080 frames uniformly without replacement, then 190 priority frames without replacement using the geometric weights. Shuffle the combined list. A frame can occur at most twice in such an epoch. Uniform passes at epochs 1, 5, 9, 13, 17 and 21–24 guarantee at least nine visits to every frame.
5. Hash the deterministic sample order and check it on resumption. Each fit gets 30,480 optimizer updates. The offset always uses every training frame once. Reweighting changes the training distribution and may reduce accuracy on common geometries.

## Three comparisons

| Run | Force objective | Sampling |
|---|---|---|
| Hybrid | Mean squared error | Uniform |
| Tail | 90% mean plus 10% worst ten | Uniform |
| Geometry | Same as Tail | Force and geometry curriculum |

Compare Tail with Hybrid for the loss effect, and Geometry with Tail for the scheduling effect. A geometry-only effect under ordinary MSE is outside this three-way comparison. Worst-ten RMSE selects the ten worst predicted atoms in each frame and takes the square root after averaging their component MSEs over validation. A maximum vector error remains a separate diagnostic.

## Reproduction

Use the same environment and caches as the hybrid benchmark. Example for one seed, using a free GPU after other workers finish. Repeat for seed 37124 with distinct service names. Set WATER_GPU to the authorized physical device. The flags are optional. A zero tail weight and omitted geometry flag leave the training recipe unchanged.

```bash
WATER_GPU=1 bash launch.sh tail123 repeat_fit.py 37123 --tail-weight 0.1 --tail-fraction 0.05
WATER_GPU=1 WATER_AFTER=tail-37123 bash launch.sh geo123 repeat_fit.py 37123 --tail-weight 0.1 --geometry
# After the control and both variants complete
"$P" objective_report.py
```

For exact source hashes, the control used local revision e725118 and the tail-only experiment c99e91c. The geometry variant added the optional schedule. Start in a fresh output tree for new settings. The immutable manifests prevent changing a running trial in place.

## Results

Means of the two paired seeds are shown below. The force columns use eV/Å. The maximum column averages each seed's largest atomic vector error. The high-force and other columns use the same training-derived threshold for all models.

| Objective | Energy (meV/atom) | Force RMSE | Worst ten RMSE | P95 frame | Maximum | High-force RMSE | Other RMSE | MD completion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 2.352 | 0.0765 | 0.2243 | 0.1384 | 2.318 | 0.0878 | 0.0706 | 4/4 |
| Tail | 2.525 | 0.0845 | 0.2516 | 0.1493 | 3.429 | 0.0957 | 0.0788 | 4/4 |
| Geometry | 2.303 | 0.0807 | 0.2366 | 0.1431 | 3.032 | 0.0911 | 0.0754 | 3/4 |

The schedule increased the high-force share of updates from 25.0% to about 32.1%. Every training frame appeared 16–38 times. Geometry sampling improved over Tail on average and on the high-force subset. The ordinary Hybrid loss still produced the lowest validation force RMSE and worst-ten RMSE. The second Geometry seed stopped at step 1,500 on start 7 because of ambiguous water assignment. This result does not identify its cause. Keep both interventions optional. A uniform-loss geometry arm would complete the factorial comparison.

[Aggregated results and split IDs](evidence/hybrid/comparison.json) · [Tail 37123](evidence/hybrid/tail-37123.json) · [Tail 37124](evidence/hybrid/tail-37124.json) · [Geometry 37123](evidence/hybrid/geometry-37123.json) · [Geometry 37124](evidence/hybrid/geometry-37124.json)
