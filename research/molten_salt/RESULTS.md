# Molten salt study · MS1–MS6

**The screening campaign finished on December 20, 2026. No potential qualified for production.** The compact NaCl fit was fast and passed the original independent accuracy check, but complementary short-range tests found spurious Na–Na attraction. Targeted labels corrected the force sign while slightly worsening ordinary validation. In MgCl₂, adding dipoles improved the response but exceeded the cost limit.

| Study | Result | Decision |
|---|---|---|
| [MS1 · NaCl labels](NACL_RESULTS.md) | 40 training and eight development labels. Median 104 seconds per accepted single point. | Passed the numerical and liquid screens. |
| [MS2 · NaCl potential](NACL_RESULTS.md) | At 1,024 atoms the local fit took 5.74 ms/step against 156.17 for frozen MACE. Independent force RMSE was 0.0614 eV/Å. | Restrict to research. At 1.92 Å an unexpected force reversal was confirmed by QE. The targeted revision has no new independent confirmation. |
| [MS3 · LiCl–KCl](TRANSFER_RESULTS.md) | The withheld 50% composition gave 0.135 eV/Å force RMSE and a 2.42 eV/Å worst atomic error. | Interpolation failed. Focus on Li-rich coverage and tail errors. |
| [MS4 · MgCl₂](TRANSFER_RESULTS.md) | Three dipole iterations reduced paired response error by 49.94% on two validation pairs. Force RMSE reached 0.1024 eV/Å and CPU cost was 2.82×. | Do not promote. A cheaper response approximation and more independent pairs are needed. |
| [MS5 · reline](MOLECULAR_RESULTS.md) | Adding bonds and angles reduced force RMSE from 0.555 to 0.464 eV/Å. Maximum chloride error remained 6.12 eV/Å. | Both models failed. Examine coverage of chloride–donor environments before refitting. |
| [MS6 · molecular ionic liquids](MOLECULAR_RESULTS.md) | All separate and joint fits failed. Unseen BMIM–TFSI force RMSE was 0.294 eV/Å. Nine frozen-generator LAMMPS baselines completed. | Withhold learned-model scaling and production transport. |

## Reference accounting

GPU Quantum ESPRESSO 7.6 single points used periodic PBE PAW. All labels were generated locally. The frozen MACE-MPA-0 model supplied trajectories and a separate baseline. No AIMD or foundation training was used. The [reference audit](evidence/reference-audit.json) identifies 189 completed jobs by input, receipt and XML hashes. Each used one GPU. Summed single-job wall times were 13.25 GPU-hours across two RTX A6000 devices. This excludes trajectory generation, fitting, unsuccessful attempts and idle time. The initial eight-hour limit applied only to MS1.

| Stage | Development labels | Separate tests or diagnostics | Convergence comparators | Total QE jobs |
|---|---:|---:|---:|---:|
| MS1 | 48 | 0 | 3 | 51 |
| MS2 | 0 | 4 confirmation + 9 compression | 0 | 13 |
| MS3 | 40 | 8 reserved | 6 | 54 |
| MS4 | 20 | 0 | 3 | 23 |
| MS5 | 8 | 0 | 3 | 11 |
| MS6 | 24 | 4 reserved | 9 | 37 |
| **Total** | **140** | **25** | **24** | **189** |

The six MS2 training-side compression labels enter only the separate retrospective ablation. The three development stress labels and all sealed tests remain outside its training set. All 189 successful outputs had nonempty stderr. Runtime floating-point diagnostics warrant retaining the logs. The largest differences against the XML representation were below 6.8 × 10⁻⁸ eV and 1.3 × 10⁻⁷ eV/Å. Numerical agreement checks the parser, not the reference physics. The four unused attempt directories comprise initialization, one corrupted initial output and two interrupted calculations. Neither interrupted calculation was counted. Each was rerun in fresh scratch.

## What the package verifies

See the [local instructions](README.md) to check manifests, recompute validation errors from the fitted models and run the NaCl example. The [NaCl](evidence/nacl/manifest.json), [mixture](evidence/ms3/manifest.json), [MgCl₂](evidence/ms4/manifest.json), [reline](evidence/ms5/manifest.json) and [molecular](evidence/ms6/manifest.json) bundles preserve separate development splits. The raw QE scratch, trajectories and blind labels stay in local run storage. All blind results apply to frozen models. New candidates need new independent tests.

The direct evidence covers sampled small cells, short dynamics, two-start comparisons and one hardware configuration. It does not demonstrate equilibrium transport, ambient-pressure density, physically calibrated partial charges, long-term safety or general transfer. The most informative next experiment is a new, independently confirmed NaCl fit with species-resolved repulsion constraints and a balanced budget for routine and short-contact configurations.
