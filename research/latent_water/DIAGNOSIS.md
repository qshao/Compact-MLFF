# Why do some water forces fail?

The evidence points to a combination of sparse local coverage and limited transfer. The current architecture can reduce some of its largest training errors. Repeating those cases alone made validation worse. The experiments below use the 48,213-parameter control with seed 37123. They are development diagnostics on correlated water frames.

![Coverage and effects of additional training](evidence/hybrid/diagnosis.png)

## Does high force explain the errors?

Only 9 atoms were common to the 304 highest reference forces and 304 largest vector errors on the 30,336 validation atoms. Of the latter, 188 were below the validation 75th percentile of force magnitude. Force RMSE increased from 0.0672 to 0.0920 eV/Å from the lowest to highest reference-force quartile. High force is a risk indicator with low recall for the worst errors. [Overlap data](evidence/hybrid/overlap.json)

## Are the difficult local geometries rare?

For each of the worst 304 atoms (54 validation frames), select a distinct validation control of the same species with nearest reference force magnitude among atoms outside the largest 5% errors. The median force magnitude was 3.002 eV/Å in each set. At the 95th percentile the relative magnitude mismatch was below 0.07%. Compare each atom to its nearest same-species training environment using two different representations.

| Distance to nearest training atom | Hard median | Control median | Hard farther in paired comparisons |
|---|---:|---:|---:|
| Four nearest H and four nearest O distances, truncated at 4 Å, Euclidean distance in Å | 0.188 | 0.089 | 87.5% |
| 85 learned local features after the shared block, Euclidean distance | 0.520 | 0.187 | 97.7% |

The independent distance descriptor supports a coverage effect. It omits angular information. Latent distances depend on the trained representation and arbitrary feature scaling. The matching procedure controls species and force magnitude. It does not control other factors such as density or trajectory identity, so these are associations.

Of the hybrid's 304 worst atoms, 157 were among MACE's worst 304, 152 among MACE-LES's, 161 among NEP's, and 148 among qNEP's. MACE achieved a smaller error for 92% of the hybrid-selected atoms. The latter fraction is biased toward MACE by selection on hybrid errors. Shared failures point to a common challenge. An independent electronic-structure calculation would be needed to evaluate reference quality. [Per-atom evidence](evidence/hybrid/diagnosis.json)

## Can training correct the errors?

Rank the 1,270 training frames by maximum vector error and freeze the identities of the worst atoms in the hardest 16 frames. Compare three copies of the same checkpoint after 128 additional updates with fresh Adam state, a learning rate of 0.00024 and the ordinary training loss. No validation labels enter the updates. The focused arms visit each selected training frame eight times. The readout arm trains only the local energy head, including routing, with all upstream features and physical terms frozen.

| Training intervention | Mean vector error on original 16 atoms | Hard-frame RMSE | Other training RMSE | Validation RMSE |
|---|---:|---:|---:|---:|
| Before | 1.653 | 0.1672 | 0.0717 | 0.0766 |
| 128 uniform training frames | 1.602 | 0.1667 | 0.0717 | 0.0766 |
| Hard frames, readout only | 1.562 | 0.1617 | 0.0727 | 0.0773 |
| Hard frames, all parameters | 1.060 | 0.1412 | 0.0768 | 0.0811 |

All units are eV/Å. Other training RMSE uses a fixed random set of 128 frames outside the hardest 16. Twelve of these were also used in the uniform intervention. Focusing all parameters reduced the original spike errors 36% but raised validation RMSE 5.9%. Readout updates alone had a smaller effect. This shows useful flexibility in the trainable features and competing demands across configurations. It does not establish a capacity ceiling or isolate one particular layer.

## Are individual atoms being overwhelmed?

On the 16 hard frames, compute the parameter gradient of the worst atom's loss and compare it to the gradients of the rest of the frame and the full training objective. A negative dot product means an infinitesimal step along the negative aggregate gradient increases that atom's loss. Three frames had a conflicting full gradient under ordinary training. With 10% weight on the worst ten atoms, one did. The respective counts on 16 other training frames were two and two. This single-checkpoint calculation excludes Adam preconditioning and momentum. It cannot predict convergence. [Gradient measurements](evidence/hybrid/gradients.json) · [Actual training comparisons](OBJECTIVES.md)

## Is there a representation problem?

There is at least one exact local blind spot. Put three equally spaced neighbors in each of two parallel rings, all 3.5 Å from a central site. Compare aligned and 60°-staggered rings. Each neighbor sees only the center within 4 Å. The two structures have equal first and second angular moments, and scalar message passing cannot resolve the twist in this star graph. The trained local features differ by at most 4.44 × 10⁻¹⁶ and the summed local energy is identical. A third-order angular invariant, the mean of the third Legendre polynomial over ordered pairs of unit vectors, is 0.1204 versus approximately zero.

This synthetic local probe excludes long-range terms, which can distinguish these geometries. Equal local energies do not imply equal force vectors. These are deliberately constructed environments, with no evidence that the same degeneracy occurs in the water data. The next architecture test should compare a third-order term with a parameter-matched control on rare configurations and on common water, including comparisons at matched local coverage. [Probe results](evidence/hybrid/angular_probe.json)

## Reproduction

From the dedicated study directory, use the documented training environment and cached inputs.

```bash
bash launch_diagnosis.sh
# After the three CPU interventions finish
"$P" diagnosis_report.py
"$P" gradient_conflict.py
"$P" force_overlap.py
"$P" angular_probe.py
"$P" diagnosis_plot.py
```
