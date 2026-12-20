# Precision study for learned periodic water interactions

The question is whether reducing precision can recover the cost of latent electrostatics and dispersion at inference. Each comparison uses the original FP64 weights from [the training study](../latent_water/RESULTS.md), with a fresh load for each mode. The runner checks checkpoint hashes. The upstream MACE-LES model, standalone native runtime and LAMMPS were unchanged.

## Method

* Neutral 64-water periodic cells from the CP2K revPBE0-D3 development set. Four validation configurations, 192 atoms each, no final evaluation data. The differences below are numerical deviations from each model's own FP64 result. They do not measure improvement against DFT.
* Local uses only a 4 Å neural model. Charge and dispersion add one periodic solver each. Both includes both solvers. Full also includes learned repulsion. The local mesh32 control has no solver to convert.
* Three warmup calls and eight blocks of five synchronized energy and force calls on the first frame, reversing mode order between blocks. The graph stays on device. Times exclude neighbor construction, loading, host transfers, stress and integration. Speed ratios use median times. TF32 was disabled. Small ratios near unity are sensitive to timing variability.
* One 17-step NVE trajectory per mode and model. The same 300 K initial velocity seed 37123, ASE Velocity Verlet and 0.25 fs step were used throughout. The drift comparison subtracts each trajectory's initial total energy, then compares its change against FP64 at each step. This 4.25 fs smoke test cannot qualify long-time dynamics. The earlier large DFT errors and heating remain unresolved.
* FP32 applies to model computations after construction of the graph and strain transformation. The gauge, ASE coordinates and integrator stay FP64. See the [precision controls](../../docs/v1/LATENT_WATER.md#precision-for-inference) for exact casting boundaries.

## Reproduction

Use the original study directory and a fresh destination for each new run. GPU 0 was selected after checking it was idle. The GPU 1 launcher stopped before it ran any calculations. The CPU command was run before adding explicit GPU index selection to the runner. Its original source remains in runs/latent/prec_cpu_source.py.

```bash
python examples/latent_precision.py data/normalized/water_v1 runs/latent/study runs/latent/prec_cpu --cpu
CUDA_VISIBLE_DEVICES=0 python examples/latent_precision.py data/normalized/water_v1 runs/latent/study runs/latent/prec0 --gpu 0
python examples/latent_precision_report.py runs/latent/prec_cpu
python examples/latent_precision_report.py runs/latent/prec0
```

On the workstation the GPU command ran under a persistent user service via `bash runs/latent/zero.sh prec0`. The raw records include times, per-step energy changes, device, model hashes, frame IDs and source hashes. Full results are in [CPU](CPU.md) and [GPU](GPU.md).

## Findings

On the RTX A6000 the full model took 65.29 ms in FP64, 65.43 ms with FP32 neural layers, 65.42 ms with FP32 reciprocal solvers and 65.20 ms in FP32. The charge-only model took 37.24 ms in FP64 and 37.50 ms in FP32. Changing precision by itself produced no meaningful GPU acceleration. Profiling kernel launches, mesh rebuilds and backward passes is necessary before assigning a cause. Larger systems may behave differently.

For the full model the mesh32 maximum force difference from FP64 was 4.84e-7 eV/Å compared with 1.60e-4 eV/Å for fp32. The maximum difference in the change in total energy across 17 steps was 4.54e-6 meV/atom for mesh32. These are short numerical checks. On one Intel Xeon Silver 4210R CPU thread mesh32 gave a 1.148× timing ratio for the full model. Keep FP64 as the default, and test mesh32 on the target hardware before adopting it.

The local code commit was e6ee488. All 45 latent and runtime tests passed, with 14 dedicated tests also passing against the unpacked project wheel. The measurements use PyTorch 2.5.1+cu124 and torch-pme 0.6.0. The full study completed on both devices. Historical application validation status is unchanged.
