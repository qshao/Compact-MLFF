# Water training record and data preparation lessons

**Design requirement.** Distinguish environments that need different forces, even when their closest distances or net force magnitudes are similar. Preserve rotation, translation and permutation symmetry. Use the full local geometry, chemical identity and relevant physical context when deciding which structures to label. Keep only features whose predictive value justifies their cost in the MD loop.

## What we trained

The following studies used the same development split of 1,270 training and 158 validation frames of 64 waters. Force RMSE is per component in eV/Å. The frozen final holdout was excluded. Comparisons with different training budgets answer different questions.

| Study | Intervention | What happened |
|---|---|---|
| [Compact capacity](CAPACITY.md) and [hybrid](HYBRID.md) | Added radial and angular correlations, learned messages and physically guided local experts | The 9,957-parameter mixture averaged 0.1330. The 48,213-parameter hybrid reached 0.0765. Multiple changes prevent assigning the gain to a single descriptor. |
| [Worst-atom loss](OBJECTIVES.md) | Gave the ten largest vector residuals per frame extra weight | Force RMSE increased from 0.0765 to 0.0845. Mean per-seed maximum vector error rose from 2.318 to 3.429 eV/Å. |
| [Force and geometry curriculum](OBJECTIVES.md) | Increased high-force exposure while retaining the worst-atom loss | RMSE improved to 0.0807 relative to that loss alone, still above the ordinary hybrid. |
| [Focused continuation](DIAGNOSIS.md) | Revisited 16 hard training frames eight times each, seed 37123 | The original spike errors fell 36%. Validation RMSE rose from 0.0766 to 0.0811. |
| [Matched continuation](RICH.md) | Compared four more epochs of uniform training, added angular orders, added chemical features and targeted replay | See the paired results and timing table. All four arms used exactly the same number of optimizer updates within each seed. |

## What the evidence supports

In the [geometry audit](DIAGNOSIS.md), only 9 of the 304 highest-force validation atoms were also among the 304 largest vector errors. Compared with same-species atoms of similar force magnitude, the worst-error atoms were farther from training environments in 87.5% of pairs by local distances and 97.7% by the learned embedding. This points to a coverage problem. These percentages count pairs, not the fraction of prediction error explained by coverage.

Two gaps can produce similar errors. A rare geometry may have too few training examples. Alternatively, a representation may give two physically distinct environments similar features. Repeating the same data supplies no new information about either gap. None of these studies added fresh reference labels, established the dominant cause or isolated one feature as responsible for the worst cases.

## Guidance for future datasets

* Generate cheap, diverse configurations with classical MD, MLFF MD and physically bounded perturbations. Include stretched, compressed and distorted environments. Retain ordinary liquid structures as anchors. Do not select solely by high reference forces.
* Compare candidates by species-resolved radial, angular and coordination features, continuous bond and contact information, and longer-range chemical or electrostatic context when relevant. Check the model embedding against an independent descriptor. A large difference in the independent descriptor between close embeddings flags a possible loss of information.
* Use expensive descriptors offline if useful. Cluster and deduplicate candidates across trajectories, then select complementary representatives before paying for single-point labels. Preserve provenance and independent splits. Add local features to the runtime only after matched quality and large-system speed checks.
* Distinguish coverage from representation by comparing new diverse labels against the same budget of ordinary labels at fixed architecture. Separately change the architecture on the same data. Report component RMSE, atomic vector percentiles and maximum, trajectory failures and wall time. This is a proposed test, not a result.

No additional environment-feature attribution experiment was run for this record.
