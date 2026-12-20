# Four local energy experts for water

## Motivation

The [learned router](CAPACITY.md) favored the same expert on 95.4% and 98.2% of atoms across the two 12-frame diagnostics. Its four experts still contributed. Removing any one of them increased the force error for both seeds. The question here is whether a fixed physical prior makes difficult environments easier to learn and improves the worst errors.

## Model

[PhysicalWater](physical_moe.py) keeps the shared neighbor encoder, one message pass, continuous Morse interaction, coordination penalty, bending term, centered latent charge and two dispersion channels. A single shared baseline and four 20-hidden-unit scalar networks form the local energy. The total parameter count is 9,901. Each expert sees 45 atomic features, a charge signal, two dispersion signals and four geometric descriptors. The experts blend only local energy corrections. This avoids weighting an entire long-range interaction by the environment of one atom. Gradients include the derivative of the blending weights.

For each atom, let w be the quintic O–H switch from 1.10 to 1.55 Å. Let n be its sum and N be one for H or two for O. The descriptors are n/N, distortion s, coordination defect d and contact score c. Divide each raw score below by the sum of the four scores.

| Expert | Physical signal | Raw score |
|---|---|---:|
| Ordinary | Always available as the baseline environment | 1 |
| Distorted | s = sum of w times ((r − 0.97)/0.16)², divided by N | 3s/(1+s) |
| Coordination | d = (n − N)² plus n² − sum of w² on H only | 6d |
| Contact | c = sum of pair-specific short-distance switches | 6c |

The contact switches fade over 0.67–0.85 Å for O–H, 2.20–2.60 Å for O–O and 1.05–1.40 Å for H–H. These are exploratory choices. The H competition term detects two partially bonded oxygens even when their weights sum to one. Saturating the distortion score prevents that term from overwhelming competing coordination in the symmetric shared-proton test. No molecule index, hard top-k operation, or fixed bond list enters the energy. All experts are evaluated.

The four labels describe routing preferences. They cannot identify individual quantum energy contributions. A close-contact expert does not impose a rigorous repulsive wall. The physical router is designed for neutral stoichiometric H/O water and cannot certify reactive chemistry.

## Router check

On 158 validation frames (30,336 atoms), the largest weight went to ordinary environments 25,789 times, distortion 3,178 times, coordination 630 times and contacts 739 times. These counts come from [geometry alone](evidence/physical/router.json) and do not depend on DFT labels. The low frequency of the last two regimes is a reason to inspect their errors separately.

## Matched pilot

The CPU experiment uses the original 48 training frames, 24 epochs, seed 37123 and the same cached derivative training objective for both fits. The control keeps the identical architecture, initialization, input features and sample order and sets every weight to 0.25 throughout training. This isolates the gate. The original 12 validation frames are also part of the full 158-frame development set. The full validation analysis assigns atoms in both models using the same geometry-only rule. The ablation zeros one expert's local correction without renormalization on the 12-frame subset. The pilot does not share the 1,270-frame training budget of the capacity experiment.

Use the response caches from [training](TRAINING.md) and [capacity](CAPACITY.md). Run from the research directory with its documented environment.

```bash
"$P" regime_audit.py
bash launch_pilot.sh
# After both fits have completed
"$P" physical_report.py
"$P" -m pytest -q test_physical_moe.py
```

## Results and limits

| Model | Energy RMSE (meV/atom) | Force RMSE | P95 frame | Worst 8 mean | Max frame | Max atom vector |
|---|---:|---:|---:|---:|---:|---:|
| [Physical](evidence/physical/physical.json) | 12.93 | 0.3004 | 0.4929 | 0.7269 | 1.4245 | 23.62 |
| [Uniform](evidence/physical/uniform.json) | 13.05 | 0.2942 | 0.4690 | 0.7249 | 1.4857 | 25.31 |

The table uses all 158 validation boxes. Force units are eV/Å. P95 and the worst-eight average use per-frame component RMSE. The two maximal errors improve with the physical gate. P95 and average force accuracy deteriorate. One seed is insufficient for a superiority claim. Neither model is ready for MD. On the original 12 frames the physical and uniform fits scored 0.2908 and 0.2855 eV/Å respectively.

| Largest geometry weight | Atoms | Physical component RMSE | Uniform component RMSE |
|---|---:|---:|---:|
| Ordinary | 25,789 | 0.1991 | 0.1926 |
| Distorted | 3,178 | 0.3549 | 0.3296 |
| Coordination | 630 | 0.9297 | 0.9214 |
| Contact | 739 | 1.0211 | 1.0334 |

The [direct force decomposition](evidence/physical/physical_outlier.json) reproduces the largest vector error at zero-based atom 182 of ch_water:0722. The nearest H is 0.804 Å away. On the y axis the reference is +7.71 eV/Å, the learned local term is −12.88, electrostatics −3.40, dispersion −0.008 and the explicit bond term +1.48. [Uniform mixing](evidence/physical/uniform_outlier.json) also predicts the wrong sign. Component decomposition locates the numerical discrepancy but does not uniquely attribute a DFT force to individual terms.

Run `"$P" physical_outlier.py` to repeat the direct comparison. Test the physical model on more training configurations with short H–H contacts before changing its interaction form. Distinguish an H–H bond from a collision using coordination and reference data before imposing a repulsive prior. Retain the high-error frames for evaluation.
