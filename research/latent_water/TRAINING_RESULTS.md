# Depth held fixed, width reduced by half

**Result.** Learned dispersion did not recover the wider model's force accuracy in this study. Auxiliary D3 labels taught the network a substantially closer approximation to the D3 component, but this did not improve total forces. No model is recommended for production MD.

## Matched comparison

These are arithmetic means of two seed-specific RMSEs, measured on the same 12 validation frames. All networks were fitted from scratch on the same 48 training frames, with identical update counts and cutoffs. The two seeds and four MD runs per architecture are too few to estimate generalization or failure probabilities reliably.

| Model | Parameters | Energy RMSE (meV/atom) | Force RMSE (eV/Å) | Completed NVE runs |
|---|---:|---:|---:|---:|
| Wide electrostatics | 3,266 | 38.21 | 0.3937 | 2/4 |
| Slim electrostatics | 1,378 | 43.22 | 0.4325 | 2/4 |
| Slim with learned dispersion | 1,395 | 43.15 | 0.4335 | 3/4 |
| Slim with D3 supervision | 1,395 | 43.59 | 0.4406 | 2/4 |

The dispersion head adds 17 parameters to Slim. The joint model has 57.3% fewer parameters than Wide, with 10.1% higher force RMSE. Its force error improved slightly over Slim for one seed and worsened for the other. Parameter counts alone do not measure execution cost. Dispersion adds a second periodic field.

Guidance reduced the dispersion component energy RMSE against the auxiliary evaluator from 37.14 to 2.18 meV/atom. Much of the difference is a nearly constant bias. Removing the mean error from each validation series for analysis only, the RMSE still fell from 4.19 to 1.86 meV/atom. D3 force-component RMSE fell from 0.0296 to 0.0232 eV/Å. The auxiliary field is an approximation to a particular D3(0) recipe, not an independently observed quantum decomposition.

The same ranking between Wide and the smaller networks held on the four validation geometries eligible for fixed-water dynamics. The mean force RMSE was 0.2375, 0.2634, 0.2629 and 0.2729 eV/Å respectively, in table order. This is a post hoc subset and cannot replace the full validation analysis.

## Validation results by seed

| Model | Seed | Parameters | Energy RMSE (meV/atom) | Force RMSE (eV/Å) | D3 RMSE (meV/atom) | Centered D3 RMSE (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| wide | 37123 | 3266 | 36.01 | 0.3829 | — | — |
| wide | 37124 | 3266 | 40.41 | 0.4044 | — | — |
| slim | 37123 | 1378 | 47.77 | 0.4585 | — | — |
| slim | 37124 | 1378 | 38.67 | 0.4065 | — | — |
| joint | 37123 | 1395 | 47.30 | 0.4558 | 40.67 | 4.67 |
| joint | 37124 | 1395 | 39.00 | 0.4111 | 33.62 | 3.70 |
| guided | 37123 | 1395 | 48.30 | 0.4657 | 1.97 | 1.77 |
| guided | 37124 | 1395 | 38.87 | 0.4156 | 2.40 | 1.95 |

## NVE outcomes

Each entry gives the step of the first failed check or completion at 2,000 steps. Temperature is sampled every 100 steps. The reported peak is over those samples, excluding any incomplete final block.

| Model | Start 1293 | Peak K | Start 1237 | Peak K |
|---|---|---:|---|---:|
| wide-37123 | 1360 (O–H limit) | 635 | 2000 (complete) | 594 |
| wide-37124 | 500 (assignment) | 649 | 2000 (complete) | 616 |
| slim-37123 | 242 (O–H limit) | 632 | 2000 (complete) | 591 |
| slim-37124 | 2000 (complete) | 628 | 1500 (assignment) | 563 |
| joint-37123 | 2000 (complete) | 656 | 2000 (complete) | 596 |
| joint-37124 | 500 (assignment) | 629 | 2000 (complete) | 585 |
| guided-37123 | 237 (O–H limit) | 627 | 2000 (complete) | 585 |
| guided-37124 | 1000 (assignment) | 642 | 2000 (complete) | 593 |

Nine of 16 runs completed 0.5 ps. Three runs exceeded the initial O–H distance envelope, and four failed molecular assignment checks. Across all runs 23,339 steps were attempted, including the step of each failure. Completion varied more by starting frame (2/8 versus 7/8) than by architecture. All runs heated substantially from the 300 K velocity initialization. The short unthermostatted trajectories started directly from reference configurations, without model equilibration. Neither the source of the heating nor long-term stability is established.

## Numerical and provenance audit

The fixed-geometry response cache matched the direct PME combined energy/force training gradient to within 7.11e-15 in the two GPU probes. Recomputed validation RMSEs for all eight reloaded checkpoints agreed with the cache within 4.6e-12 meV/atom and 5.6e-17 eV/Å. Maximum checked force finite-difference error at 1e-5 Å was 2.82e-9 eV/Å. LAMMPS forces agreed with fresh reference checks to within 8.3e-15 eV/Å. Twenty-one tests passed. Numerical consistency does not remedy the physical failures.

The first evaluation attempt stopped because the checker compared absolute predictions with shifted labels. Restoring a common gauge fixed the checker without changing fits or tolerances. A subsequent attempt ended at an ineligible second starting geometry. The reported comparison reran all models on the same two eligible starts. The original logs remain under runs/stability.log and runs/nve.log. Cache preparation and training used GPU 0. The matched trajectories used GPU 1 after GPU 0 became occupied. Both are RTX A6000 cards.

For the next study, separate the effect of short-range fitting from the dispersion target. Compare a better-resolved angular and bond representation against the same controls and use multiple independently equilibrated starting states. Keep the present fixed-water failure criteria. Additional long-range channels alone have little support from this comparison.

[Method and reproduction](TRAINING.md) · [Fit, validation and trajectory data](evidence/training/outcomes.json) · [Fit protocol](evidence/training/fits.json) · [MD protocol](evidence/training/matched.json)
