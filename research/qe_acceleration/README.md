# Quantum ESPRESSO GPU tuning plan

**GPU solver and I/O benchmarks started on December 20, 2026.** The goal is to reduce elapsed time per accepted DFT label in the [molten-salt campaign](../hybrid_v2/TRAIN256.md). The first target is 1.5× throughput, with 2× as a stretch goal. Neither speedup has been demonstrated.

## Measured starting point

[Timing records](baseline.csv) preserve the first 40 engine logs per salt in lexicographic path order at the time of review. These are training configurations. Each row records the SHA-256 of the original log under `runs/hybrid_v2/train256/qe/<configuration>/<attempt>/engine.log`. This convenience sample is useful for locating expensive routines. Re-run matched controls before claiming speedups.

| Median wall time in seconds | NaCl, 64 atoms | MgCl₂, 96 atoms |
|---|---:|---:|
| Total PWSCF | 104.2 | 189.6 |
| Electronic cycle | 93.7 | 173.9 |
| Band calculation | 48.3 | 100.6 |
| PAW potential | 24.5 | 39.6 |
| Density accumulation | 8.7 | 16.7 |
| Forces | 1.4 | 3.3 |
| SCF iterations (count) | 16 | 14 |

Band calculation, PAW potential and density accumulation are inside the electronic cycle. The first two account for roughly 70–74% of total wall time by ratio of medians. PWSCF timing excludes queue delays and external launch and audit overhead. The timers alone cannot identify whether CPU work, GPU kernels or transfers dominate a routine.

## Current scope

The CPU thread study ended after six completed trials. The eight original cases and their input receipts remain the reference set. The worker keeps two threads fixed in the container and runs one calculation at a time on GPU 1. All benchmark outputs are separate from training labels. Final holdouts stay sealed.

## Proposed experiments in order

| Phase | Experiment | Decision |
|---|---|---|
| P1 | Thread sweep discontinued | Retain the production layout. |
| I/O | Suppress wavefunction or density output | Measure retained scratch and paired elapsed time. |
| P2 | Vary charge mixing, mixing history, preconditioning and initial wavefunction settings one at a time | Compare time to convergence and failure rate at fixed final tolerance. |
| P3 | Tune Davidson subspace size and compare supported eigensolvers | Measure band time and peak memory alongside total elapsed time. |
| P4 | Profile representative frames with Nsight Systems, then inspect costly kernels with Nsight Compute | Test persistent buffers and fewer transfers only where traces show material overhead. |
| P5 | Prototype batched PAW radial operations or fused GPU kernels in a separate QE build | Proceed only if profiling justifies source maintenance. |
| P6 | Explore lower precision in early iterations or selected matrix operations | Retain FP64 final convergence, energy and forces. Verify every candidate against the control. |

## Proposed acceptance checks

Use identical unrelaxed geometries, cells, PBE PAW files, occupations, Γ-only sampling and cutoffs. Maintain the final SCF threshold of 10⁻¹⁰ Ry. Require every benchmark frame to converge and pass the [independent XML audit](../molten_salt/audit_qe.py). Compare each candidate with the unchanged control on each frame.

| Quantity | Maximum allowed difference |
|---|---:|
| Absolute energy per atom | 0.1 meV/atom |
| Force component RMSE | 0.001 eV/Å |
| Largest atomic force vector difference | 0.005 eV/Å |

Keep the validated executable and production settings unchanged until a separate adoption decision. The baseline uses QE 7.6 on RTX A6000, CUDA compute capability 8.6, OpenMP enabled, MPI disabled, Davidson diagonalization and two OpenMP threads. Wavefunction and density cutoffs are 68/480 Ry for NaCl and 60/480 Ry for MgCl₂.

Local build records are in `runs/p7/gpu_engines_001/qe76_compile.sh`. The baseline executable SHA-256 is `5532a21d4cb64841215afdc44eaa414749967ddea506fbf887ceefaf0c9546ba`. See the [engine profiles](../../configs/gpu_engines.example.yaml), [QE input reference](https://www.quantum-espresso.org/Doc/INPUT_PW.html) and [QE timing guide](https://www.quantum-espresso.org/Doc/pw_user_guide/node19.html).


## GPU solver and output study

The persistent worker `qe-staged-gpu1` verified 12 inputs using the archived [P1 plan](threads.py). It can run independently of the discontinued thread study. Four NaCl cases and two original/outer MgCl₂ pairs cover both typical and slower convergence. Each run uses fresh scratch.

[Input definitions](solver_inputs.py) preserve the archived control input byte for byte before inserting only the declared settings in CONTROL for disk_io or ELECTRONS for solver settings. The code parses the transformed input and checks that all remaining settings and atomic cards are unchanged. It uses the same executable, geometry, pseudopotentials and SCF threshold. The [QE input reference](https://www.quantum-espresso.org/Doc/INPUT_PW.html) documents these parameters. The local 7.6 source also accepts the RMM–Davidson solver.

| Phase | Setting | Purpose |
|---|---|---|
| I/O | disk_io minimal | Retain XML without density or wavefunctions |
| I/O | disk_io nowf | Retain XML and density without wavefunctions |
| P2 | mixing_beta 0.50 or 0.85 | Compare damping with the 0.70 reference |
| P2 | mixing_ndim 12 | Increase mixing history from eight |
| P2 | mixing_mode TF | Test Thomas–Fermi preconditioning |
| P3 | diago_david_ndim 4 | Increase the Davidson workspace from two |
| P3 | diagonalization rmm-davidson | Alternate RMM-DIIS and Davidson |

The [staged schedule](staged.py) supersedes the original full sweep after the first NaCl results were observed. It reuses the same trial receipts, input hashes and accuracy gates. The separate staged.json records the policy hash and case lists. Screening is exploratory and a single timing can eliminate a useful candidate.

| Stage | Cases per salt | Maximum calculations across both salts |
|---|---|---:|
| Screen | First original frame, all eight variants and control | 18 |
| Challenge | NaCl 7602 at 16.8 ps or MgCl₂ 9202 outer at 14.5 ps, up to three variants and control | 8 |
| Confirmation | Two separate training melts per salt, one finalist and control, three repeats | 24 |

At each stage compare both the paired control and historical labels. Require convergence, XML audit, no retries and parity on every pair. [Speed selection](solvers.py) requires at least 1.05× aggregate throughput and a majority of wins. Storage selection requires zero retained wavefunction bytes, at least 50% less scratch and at least 98% of control throughput. Scratch sizes measure retained files. They cannot quantify total disk traffic or blocked time.

Advance the fastest qualifying P2 and P3 settings. Also test the best of those with the qualifying I/O mode saving the most space. If neither solver qualifies, advance the storage option alone when eligible. On the challenge choose the fastest qualifying setting, preferring storage savings within 2% of the fastest speed when both meet the speed gate. If only storage qualifies, take that option. Skip a salt with no finalist. Confirm independently on seeds 7604 and 7605 or 9203 and 9204. Review confirmation separately before adopting any setting. An interrupted SCF may require a fresh calculation. Completed trials survive restarts.

The [trial runner](solver_run.py) records XML validation, command output, time, iteration count and sampled device memory every five seconds and QE wall timers. Nested timers overlap. Brief memory peaks can be missed. Timings include launch through XML auditing and exclude queue time. The independent scratch tree is `runs/qe_acceleration/gpu-io-001`. Inspect worker.log, screen/selection.json, challenge/selection.json and confirmation/report.json as they appear. Empty confirmation tables indicate no qualifying candidates. A partial result without an audit must be inspected before resumption.

```bash
systemctl --user status qe-staged-gpu1 --no-pager
tail -n 10 runs/qe_acceleration/gpu-io-001/worker.log
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
.venv/bin/python -m qe_acceleration.staged --check
.venv/bin/python -m pytest -q research/qe_acceleration
# Only when the solver service does not already exist
bash research/qe_acceleration/start_staged.sh
```

P4 remains a profiling experiment. Use the measured solver timings to choose the traces for Nsight Systems and Nsight Compute. P5 kernel changes require evidence of a bottleneck and a separate executable for comparison.
