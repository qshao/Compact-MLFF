# P1–P5 results on one RTX A6000

**Engineering result only, 2026-12-19.** CUDA graph replay with standard LAMMPS integration was fastest on the tested 64-water box. Use that path for the next experiments. At 4,096 waters most of the force evaluation gain came before replay. Batching the transforms by itself provided only a small incremental gain.

The same 3,398-parameter full model was used throughout, with a 4 Å neural cutoff, two dispersion channels, latent charges and repulsion. The tests used the first validation box ch_water:1293 and fixed-density replications. Replicas are performance inputs only. No fitting, holdout evaluation or changes to the production backend were involved.

## FP64 energy and force timing

Times are median milliseconds per call. The ratio compares the original calculator to graph replay.

| Waters | Original | Cached | Batched | CUDA | Replay | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 62.69 | 31.49 | 31.25 | 16.77 | 1.32 | 47.56× |
| 128 | 63.21 | 31.89 | 31.47 | 16.80 | 1.92 | 32.97× |
| 256 | 62.81 | 32.00 | 31.53 | 16.72 | 3.01 | 20.88× |
| 512 | 63.95 | 32.14 | 31.80 | 16.77 | 5.23 | 12.23× |
| 1,024 | 67.05 | 32.17 | 31.76 | 16.31 | 9.76 | 6.87× |
| 2,048 | 74.45 | 33.50 | 32.79 | 20.05 | 18.76 | 3.97× |
| 4,096 | 119.68 | 59.12 | 57.69 | 38.17 | 37.43 | 3.20× |

Maximum absolute differences across the table were 5.68e-13 eV per box and 7.11e-15 eV/Å per force component.

## Fixed-cell NVE with 64 waters

| Method | Steps/s | Ratio | List builds | Max endpoint Δx (Å) | Final temperature (K) | ΔE (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| reference | 14.96 | 1.00× | 12 | 0 | 744.0 | -0.2241 |
| eager | 52.98 | 3.54× | 12 | 6.22e-15 | 744.0 | -0.2241 |
| graph | 310.76 | 20.77× | 12 | 4.44e-15 | 744.0 | -0.2241 |
| resident | 290.00 | 19.38× | 5 | 7.9e-14 | 744.0 | -0.2241 |

## Reading the results

The seven-size series uses prepared, device-resident edges, two warmup calls per path and six blocks of three energy and conservative force calls, reversing the order each block. CUDA synchronization surrounds each block. No graph setup, neighbor construction, data transfer, pressure or integration occurs inside those timings. Original is the full torch-pme calculator. Cached adds cell and filter reuse, shared interpolation and a first-derivative simplification. Batched adds shared FFT execution. CUDA adds custom assignment and adjoints, and Replay captures the force call. The final series supersedes the initial three-size probe.

LAMMPS timings use a different protocol. The callback receives full lists and ghost images from LAMMPS. Reference evaluates the original model on the in-cutoff edges. Eager uses the custom CUDA kernels. Graph adds replay. These three use LAMMPS integration with a 0.25 Å skin. Resident uses a 1.5 Å skin and Compact-MLFF integration, with LAMMPS refreshing the list at each block boundary. Its timing includes boundary synchronization, list refresh and run zero. Each used one initial force evaluation, two warmup steps and three consecutive 20-step timed blocks at 0.25 fs. Startup, file setup, capture and independent numerical checks are excluded. These are single short trajectories. Do not multiply the two timing ratios or extrapolate them to long simulations.

Five fresh reference checks per trajectory compared energies and force components, including the energy returned to LAMMPS. The maximum force difference was below 7e-15 eV/Å. The largest resident boundary energy discrepancy was 2.49e-14 eV. All paths retained the initial water assignments, yet the temperature rose from 300 K to 744 K over just 15.5 fs. The model remains unsuitable for physical predictions. No thermodynamic, stress or long-run stability claim follows.

## Profiling and independent checks

For five calls the [baseline profile](evidence/baseline.txt) recorded 7,080 individual kernel launches and 7,990 CUDA activities. The [optimized profile](evidence/replay.txt) recorded five graph launches, 30 individual launches and 1,875 CUDA activities. Summed self CUDA time changed from 24.524 to 6.443 ms. Profiling adds overhead. The optimized profiler includes cell and species checks, edge copies and cloned outputs. The timing table uses direct calls with fixed graph buffers.

The [independent stencil check](evidence/adjoint.txt) found maximum deviations of 4.44e-16 in density, 3.55e-14 in the position derivative and 1.78e-15 in the field-parameter derivative. Absolute tolerance was 1e-10. Five [CPU tests](evidence/tests.txt) covered finite differences, different channel counts and cache rejection. The [CUDA parity checks](evidence/check.txt) used two validation frames and three models, with a 1e-8 absolute energy and force threshold. See [MD records](evidence/md/compare.json), [raw timing blocks](evidence/series/) and [reproduction instructions](README.md).

Workstation GPU 0, FP64, PyTorch 2.5.1+cu124, torch-pme 0.6.0, nvcc 12.1, LAMMPS 22 Jul 2025 Update 4, one MPI rank and one OpenMP thread. The comparison uses the existing full checkpoint and unchanged Compact-MLFF integrator. Native binaries, water data and checkpoints are excluded from the research source.
