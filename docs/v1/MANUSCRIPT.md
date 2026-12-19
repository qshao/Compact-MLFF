# Compact-MLFF for iterative design and evaluation of compact machine-learned force fields

For the current release see [rc15 results and limitations](RC15.md). The measurements below describe earlier experiments.

*Software manuscript draft for maintainer review. Authorship, archival identifiers and availability statement remain open.*

## Abstract

Compact-MLFF organizes the choice of structures, reference fidelity and model capacity into a bounded experiment. Users define a chemical domain, accuracy criteria and a labeling budget. The framework records the candidates it considered, costs it incurred and reasons for withholding or exporting a development model. A small water study illustrates why development acceptance and independent confirmation must be reported separately. A selected 798-byte potential missed the independent dimer force limit by more than a factor of ten. A five-seed replay also found no advantage for the adaptive acquisition rule. These results motivate an interface for testing alternative algorithms under shared constraints.

## Motivation and scope

An inexpensive force field may require expensive reference labels. An experiment comparing proposed improvements should distinguish the effect of sampling from that of the estimator and reference recipe. A common workflow can hold some of these choices fixed, expose remaining differences, and preserve unsuccessful outcomes. Compact-MLFF targets small, domain-specific models and supplies synthetic cases for software testing.

## Methods

The [workflow diagrams](ARCHITECTURE.md) show how the controller partitions development structures by source group. Candidate structures can come from a stored pool, short model-driven trajectories or geometric perturbations. Operations can deliberately compress contacts. Geometry screens and local descriptor distances prioritize candidates without evaluating reference forces. A label ledger records the selected evaluations and their identities.

Fixed calibration estimates an energy shift on a training anchor and tests transfer on additional structures. Adaptive correction uses matched levels and scheduled checks. Failed transfer can trigger target evaluations. The controller assesses compact models on development validation systems using energy per atom, Cartesian force errors and worst components. It can enforce coverage and resource constraints before export. The independent confirmation stage consumes a frozen choice and its original energy convention. Installed scoring extensions can vary the ranking of admissible candidates at four stages.

## Evidence from the earlier 0.5 experiments

These results summarize archived development studies. The current candidate adds software interfaces and packaging. The experiments were not rerun to tune the new release.

A water geometry example attempted 256 proposals and selected eight in two rounds with zero reference calls during generation. Descriptor coverage of a compressed probe does not measure model accuracy. In a separate mixed water and ethanol GPU xTB pilot, no tested architecture met all limits.

The periodic water replay used 16 development pool structures and four validation structures labeled with QE PBE. Each policy received six initial structures and four additions per seed. The estimator used eight Gaussian functions per element pair. Feedback for allocation came from training points. We averaged the two system-level force RMSE values and report mean and sample standard deviation over seeds 17, 41, 73, 113 and 137.

| Policy | Mean force RMSE (meV/Å) | SD (meV/Å) |
|---|---:|---:|
| Random | 783.36 | 1.55 |
| Farthest environments | 782.75 | 1.94 |
| Force disagreement | 781.73 | 1.49 |
| Adaptive | 783.48 | 2.05 |

The replay matched label counts. Computational overhead differed. With four reused validation frames the comparison offers little evidence about performance on new trajectories.

The molecular search considered two radial baselines and 24 seeded network architectures with four to six training frames and two development validation frames at PBE/def2-SVP. The selected five-frame network occupied 798 serialized bytes, excluding runtime weight reconstruction and working memory. Predictions were locked before reference calculations for two additional monomers and two dimers.

| Independent group | Energy RMSE (meV/atom) | Force RMSE (meV/Å) | Worst force component (meV/Å) |
|---|---:|---:|---:|
| Preset limit | 10 | 500 | 2,000 |
| Monomer | 7.49 | 314.85 | 696.93 |
| Dimer | 751.30 | 5,354.64 | 18,731.30 |

The dimer missed all three limits. The data cannot separate limited structural coverage, model capacity and optimization effects. The four geometries provide a small independent check. They cannot establish trajectory stability or thermodynamic accuracy.

## Reproduction and community work

The [tutorial](TUTORIAL.md) reproduces the synthetic software workflows. Original reference calculations, frozen data and trained models are outside the portable distribution. The numerical tables summarize the project's archived 0.5 verification report dated December 18, 2026. Reproducing those numbers requires the original study contracts, reference data and environments. No production potential is offered.

Promising contributions include independent trajectory splits, higher-capacity compact estimators, alternative acquisition functions and cost measurements on additional hardware. Report negative outcomes and compare strategies at matched budgets. See the [extension API](PLUGINS.md) and [component acknowledgments](../../THIRD_PARTY.md).
