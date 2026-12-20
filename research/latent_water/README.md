# Learned electrostatics and dispersion in water

This dedicated research directory contains the CUDA and LAMMPS experiments for Compact-MLFF's latent water model. The framework remains the source of the encoder, saved FP64 weights, training protocol, protected splits, integrator and reference calculator. The experiments do not change the default runtime or model format.

* [Full LAMMPS comparison with standard and cuEquivariance MACE](MATCHED_MD.md)

## Public checkout

Use Python 3.11 and run these commands from the repository root. The first command group runs synthetic CPU tests. It needs no water dataset, trained weights, LAMMPS, GPU or CUDA compiler.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[latent,test]'
python -m pytest -q tests/test_latent.py
(cd research/latent_water && python -m pytest -q test_*.py)
```

Inspect the archived full MD timings without running simulations. The plotting command is optional and regenerates the existing figure.

```bash
cd research/latent_water
python matched_report.py --archive
python -m pip install matplotlib
python matched_plot.py
```

The directory contains experimental code, protocols and results. Dataset files, DFT labels, trained parameters, binaries, installed engines and job directories are excluded. The tests and archived tables are independently usable. Running the original fitting and timing scripts requires the exact local inputs and prior job receipts described in each study. The tables are development evidence. GPU identifiers have been pseudonymized and local paths removed. Historical script hashes, archive digests and revision IDs describe the original runs. Public source changes for portability and redaction can prevent a byte-for-byte match. Use a separate working copy for new results.

### Optional workstation runs

* The Bash launchers target Linux, user systemd, NVIDIA GPUs and the repository's shared GPU lease. Use the root .venv for the research interpreter. Set MACE_PYTHON to an absolute interpreter path for an environment with MACE, torch-pme, cuEquivariance and LAMMPS. The matched benchmark used MACE 0.3.16, cuEquivariance 0.10.0, torch-pme 0.6.0 and PyTorch 2.11.0+cu126.
* Install the LAMMPS Python module and matching shared library. For a source installation, set LAMMPS_PYTHONPATH to the directory containing the lammps package and LAMMPS_LIBDIR to the directory containing liblammps.so. The shared library must support the fix external callback.
* Build from this directory with bash build.sh. Set NVCC to the desired compiler path and CUDA_ARCH to the target architecture. The defaults are nvcc and sm_86. The native stencil, resident integration and angular kernels are experimental. Never load an untrusted checkpoint.

## Studies

* [Smoothness and physical validation plan](SMOOTHNESS.md)
* [Training record and data preparation lessons](DATA_PREPARATION.md)
* [Angular orders 3 and 4, H/O chemistry, targeted sampling and large-box CUDA timings](RICH.md)
* [Where force errors come from](DIAGNOSIS.md)
* [Worst-atom loss and geometry-aware training](OBJECTIVES.md)
* [Physically guided mixture and matched CUDA replay](HYBRID.md)
* [Local energy experts with physical routing](PHYSICAL_MOE.md)
* [Capacity sweep and four-expert latent routing](CAPACITY.md)
* [Continuous bond models and comparison with MACE and NEP](BONDING.md)
* [Model and training instructions](../../docs/v1/LATENT_WATER.md)
* [Initial nine-model comparison](../../reports/latent_water/RESULTS.md)
* [Precision study](../../reports/latent_precision/README.md)
* [P1–P5 measurements](RESULTS.md)
* [Controlled dispersion training study](TRAINING.md) and [validation and NVE outcomes](TRAINING_RESULTS.md)

## Implementation

1. **P1 profiling.** `profile_gpu.py` records CPU dispatch and GPU work with PyTorch Profiler for five calls after warmup. Use independent synchronized wall timings for throughput.
2. **P2 fixed-cell cache.** `accelerated.py` initializes the pinned torch-pme filters, inverse cell, volume, mesh dimensions and self corrections once. The field weights and positions are evaluated anew. The charge field has zero mean. The dispersion zero mode remains in the filter. The cached variant also shares interpolation and uses the first derivative of a symmetric quadratic form, so its gain cannot be attributed to the cache alone.
3. **P3 batched FFTs.** Charge and both positive dispersion channels share one batched forward and inverse FFT using torch-pme's KSpaceFilter, with separate signed energy scales and kernels. The grid must be identical for each channel. The batched and separate paths are timed independently.
4. **P4 CUDA.** `stencil.cu` deposits all channels on the same six-node-per-axis Lagrange stencil and evaluates its analytic adjoint for positions and latent parameters. `native.py` supplies those derivatives to PyTorch, which differentiates the shared encoder and local terms. The fixed-cell energy is quadratic in deposited density. Applying its symmetric filter once gives the first derivative before self subtraction. This eliminates a redundant FFT backward pass. Only first derivatives are supported. `verify_native.py` compares density and both adjoints to the original torch-pme interpolation with a random incoming field.
5. **P5 LAMMPS.** `lammps_water.py` requests a full binned list using pair style zero. A fix external callback maps periodic ghost IDs to owners and keeps their lattice shifts. Rebuilds replace the edge tensors in place. Extra skin edges have zero contribution through saturation of the smooth cutoff. Padding uses an out-of-range self image. Overflow aborts instead of dropping pairs. Ordinary integration uses LAMMPS fix nve. The resident experiment uses the existing Compact-MLFF Verlet kernel in `device.cu` through `resident.cu`, with position, velocity and force arrays on the GPU for each block. LAMMPS refreshes the binned list with run zero at block boundaries. A displacement of half the skin, a nonfinite result or a contact below 0.35 Å invalidates the block. Rejected blocks are discarded, with no automatic smaller-step retry.

## Reproduce on this workstation

Use the existing normalized water_v1 files and runs/latent/study checkpoints. No final holdout data are opened. The training command is in the model guide. Use the same torch-pme 0.6.0 wheel because the optimization reads its internal filter and interpolation interfaces. Native compilation targets SM 86 and defaults to the workstation CUDA 12.1 compiler. The LAMMPS Python module and shared library must be from the same build with Python callback support, fix external, fix nve and pair zero.

From this directory run the following, submitting GPU jobs sequentially. Each command with launch.sh returns immediately. Wait for success of one before submitting the next. The launcher waits for idle GPU 0, then the worker acquires the framework lease. The workstation launcher expects a user systemd session and the local paths in launch.sh. A different environment can run the Python commands directly under an equivalent GPU allocation.

```bash
export ROOT=$(cd ../.. && pwd)
export PYTHONPATH="$ROOT/src:$ROOT/runs/latent/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P="$ROOT/.venv/bin/python"
bash build.sh
"$P" -m pytest -q test_engine.py
"$P" check.py
bash launch.sh baseline profile_gpu.py
bash launch.sh check check.py --gpu
bash launch.sh adjoint verify_native.py
bash launch.sh replay profile_gpu.py replay
bash launch.sh series measure.py series
bash launch.sh compare md_compare.py md
"$P" summarize.py
```

For example, inspect the measurement service with `systemctl --user status water-series.service` and its disk log at `runs/series.log`. Use fresh service names for retries. The series and trajectory comparison resume at completed sizes and modes respectively. Reuse their output directories only with identical code, models and settings. Use new directories for altered experiments. The recorded measurements can also be regenerated from the preserved JSON in evidence using `"$P" -c 'from pathlib import Path; from summarize import table; print("\n".join(table(Path("evidence"))))'`.

## Scope

The fast path expects a fixed cell, stable atom order, frozen parameters, FP64 and one CUDA device. Construct a fresh engine for each different cell, atom count, species order, model or graph capacity. Engine.step borrows prepared tensors, and graph outputs are overwritten on replay. Use Engine.evaluate to check the frame and copy graph outputs. Use the original calculator for stress, virials, differentiation through force labels and training. No fast pressure, NPT, multiple ranks or general chemistry support is claimed. This is an experiment with a Python LAMMPS callback and a separate GPU block driver. It is not an installed LAMMPS pair style.
