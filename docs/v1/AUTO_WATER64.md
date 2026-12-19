# Automatic training pilot on 64 periodic water molecules

For the current release see [rc15 results and limitations](RC15.md). The measurements below describe earlier experiments.

A single NVIDIA RTX A6000 ran the [water policy](../../configs/auto_water64.json) on 14 stored development frames with a Quantum ESPRESSO PBE target. Seven frames from three groups trained the models. Three frames from one group guided tuning. Four frames from two separate groups evaluated the locked model. No new DFT calls were made. The pilot preceded final CLI, parameter screening and qualification changes. The archived decisions were checked again with the release code.

Six candidates entered successive halving over 3, 8 and 18 epochs. Two teacher architectures and three student variants reached the final comparison with seeds 17, 41 and 73. All four shortlisted proposals passed the teacher filters. Their pseudo-labels provide no independent accuracy evidence.

| Model | Initial P95 in ms | Median P95 across six later blocks in ms | Median later MD steps/s |
|---|---:|---:|---:|
| Angular 16 | 6.75 | 15.77 | 51.4 |
| Radial 8 | 5.31 | 13.60 | 57.4 |
| Reference student | 5.15 | 13.65 | 57.3 |
| Distilled student | 5.03 | 13.68 | 56.9 |
| FP32 student | 6.11 | 8.55 | 88.4 |

The initial timing used 30 changed-coordinate evaluations per candidate. Six shuffled follow-up blocks used 50 each on the same tuning frame. Both runs used warmup and synchronization. The speed ranking changed. The timing shift between runs remains unexplained. The two matched students had essentially identical tuning force RMSE near 202.52 meV/Å. This experiment establishes neither a distillation advantage nor a reproducible speedup over the reference student. FP32 reduced tensor storage from 1,224 to 612 bytes. JSON size is a separate measurement.

The initial fastest rule locked the 4,128-byte distilled model. Its results met the illustrative development limits.

| System | Energy RMSE in meV/atom | Force component RMSE in meV/Å | Maximum component error in meV/Å |
|---|---:|---:|---:|
| run_a | 1.21 | 207.39 | 1001.70 |
| run_b | 2.97 | 205.40 | 950.24 |
| Limit | 5 | 300 | 2000 |

The locked model ran 60.55, 48.64 and 22.13 MD steps/s in separate scaling measurements with 192, 384 and 1,536 atoms at 0.25 fs per step. Short dynamics checks covered 25 fs per validation group. The outcome was DEVELOPMENT_MATCH. These data cannot establish liquid equilibrium behavior, independent accuracy or production stability. Native teacher adapters were outside this pilot. The user must supply compatible development data to run the policy.
