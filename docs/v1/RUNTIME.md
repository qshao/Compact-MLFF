# Native force-field runtime

libcompactmlff executes the built-in radial, angular and single-message residual models. Python trains the models. C++17 computes energy, forces and configurational virial with explicit derivatives. The same C interface drives CPU and CUDA. The portable distribution includes sources. Build a shared object for the target machine.

## Install and test on CPU

Use a Linux environment with Python 3.11+, CMake 3.18+, a C++17 compiler, OpenMP and OpenSSL development headers. Static Python wheels for the dependency packages do not include those system headers. The base package is enough to load an existing export. Training and reference comparisons use the neural extra.

From the unpacked source tree, in a fresh workspace, run

```bash
python -m pip install '.[neural,test]'
compact-mlff study runtime-build build/cpu
python -m pytest -q tests/test_runtime.py
export CMLFF_LIBRARY="$PWD/build/cpu/libcompactmlff.so"
python examples/portable.py demo/solid solid
compact-mlff portable import demo/solid/recipe.json demo/solid/data
printf '%s\n' '{"native_threads":2,"objective":"accurate","epochs":[1,2],"seeds":[17,41],"candidates":3,"attempts":3,"repeats":3,"md":{"steps":10,"dt_fs":0.1,"temperature_K":10}}' > demo/policy.json
compact-mlff study auto demo/solid/data/study.yaml demo/search --policy demo/policy.json
compact-mlff study verify demo/search
```

This is a synthetic software test. A study with NO_MATCH has no export. For a development winner, run

```bash
compact-mlff study runtime-export demo/search/model demo/example.cmlff
compact-mlff study runtime demo/solid/data/study.yaml demo/check --study demo/search --library "$CMLFF_LIBRARY" --threads 1 2 --blocks 3 --repeats 5 --steps 10
compact-mlff study verify demo/check
```

Use trusted local libraries and study directories only. A shared object executes code with your permissions. Export creates a new file. The runtime report includes the original winner, library hash, tuning and validation IDs, numerical tolerances, timing samples and the selected execution settings. PASS concerns numerical development only.

## CUDA and architecture selection

Build with the CUDA toolkit including Thrust. Supply the architecture for the target GPU with native FP64 atomic addition. The following example targets an RTX A6000 on physical GPU 1. Use a configured persistent systemd user manager as described in [GPU setup](GPU.md). Prepare a stored development study first.

```bash
compact-mlff study runtime-build build/gpu --cuda --architecture 86 --compiler "$(command -v nvcc)"
export CMLFF_LIBRARY="$PWD/build/gpu/libcompactmlff.so"
compact-mlff study auto water/study.yaml runs/search --policy configs/runtime_water64.json --gpu 1
```

Wait for the service to finish. Check the log and verify the campaign. For an eligible winner, submit the next service on an idle GPU.

```bash
compact-mlff study verify runs/search
compact-mlff study runtime water/study.yaml runs/check --study runs/search --library "$CMLFF_LIBRARY" --gpu 1 --threads 1 4 8 --steps 2000 --blocks 5 --repeats 40
compact-mlff study verify runs/check
```

A positive native_threads in the [automatic policy](AUTO.md) enables native candidate screening. The grid is filtered by supported families and dimensions. Each candidate is exported to a temporary file, checked against PyTorch on tuning inputs and timed with the compiled evaluator. The median P95 of three blocks replaces the original latency for finalists. Timing includes host transfers and ASE. The parameter and serialized payload criteria continue to describe the original neural model. Native trial bytes are checked separately. Device memory uses a conservative combination of PyTorch instrumentation and resident CUDA buffer sizes. Native memory excludes driver overhead and temporary Thrust allocations. The original PyTorch validation gates still apply to the winning neural bundle. A failed selection cannot be replaced from validation data.

The runtime command locks execution settings separately for a frozen model. It compares CPU thread counts and, with --gpu, CUDA. For each setting it compares per-atom energy, maximum force component and stress to PyTorch. Numerical checks include translations, rotations, equivalent atom permutations, periodic wrapping, replication, energy derivatives and cell strain where applicable. It times surviving settings and PyTorch controls in shuffled blocks. The fastest eligible native setting by median MD steps/s is frozen before development validation. A speed difference below timing noise carries little evidence. Inspect all blocks in runtime.json. Validation checks the selected precision and runs NVE on a representative of each validation group. No new reference calculations occur.

Use --resume with the original arguments after interruption. Immutable stage files allow recovery at completed screens, blocks and trajectories. An interrupted trajectory restarts from its initial frame. Keep the study, source, policy, library, hardware and environment unchanged. Use fresh directories for new comparisons. Avoid concurrent GPU-intensive jobs on the same physical device.

## Python and C

```python
from ase.io import read
from compact_mlff.runtime import Native

atoms = read("demo/solid/data/pool.extxyz", index=0)
with Native("demo/example.cmlff", "build/cpu/libcompactmlff.so",
            threads=2, backend="cpu", mode="double") as calculator:
    atoms.calc = calculator
    print(atoms.get_potential_energy(), atoms.get_forces()[0])
```

For custom C clients see [cmlff.h](../../src/compact_mlff/runtime/native/cmlff.h). Use cmake --install build/cpu --prefix "$PWD/install" to install the library and header locally. Check cmlff_version(), call cmlff_load once, call cmlff_compute at each step, and release the context with cmlff_free. Check the return code before reading outputs. cmlff_error returns the thread-local diagnostic. Supply one context per concurrent caller. CUDA uses the current visible device. Low-level callers must manage device isolation and enforce neutral closed-shell state.

Coordinates and row-vector cells use Å. Atomic numbers are C ints. All real-valued input and output buffers are contiguous doubles. Output is total energy in eV with the training gauge restored, forces in eV/Å and the full row-major configurational virial in eV. ASE tensile stress equals negative virial divided by volume. Isolated systems have no ASE stress. No kinetic term is included.

## LAMMPS

For periodic radial and angular deployments start with the [MPI pair style and monitored campaign](CAMPAIGN.md). The following callback is an additional option for single-rank runs including message-passing models.

Use LAMMPS as the primary MD engine for fully periodic systems with a compatible exported `.cmlff` model. LAMMPS integrates the equations of motion and libcompactmlff evaluates the force field in FP64. Launch the driver explicitly. The study commands retain their ASE validation protocols and OpenMM remains available for classical reference calculations.

The [64-water benchmark](ACCELERATORS.md#paired-fp64-measurements) measured 2,256 steps/s with the cached CUDA evaluator, a 1.87× improvement over the earlier evaluator in LAMMPS. OpenMM ran a separate classical potential experiment. The measurements do not rank engines on identical workloads.

[The example driver](../../examples/lammps_runtime.cpp) uses the external force callback in a separately built LAMMPS SMALLBIG library. Link against both liblammps and libcompactmlff, including any dependencies of a static LAMMPS build. With shared libraries already on the library path, one example is

```bash
c++ -std=c++17 -I"$LAMMPS_PREFIX/include/lammps" -Iinstall/include examples/lammps_runtime.cpp -L"$LAMMPS_PREFIX/lib" -Linstall/lib -llammps -lcompactmlff -o cmlff-lmp
# With a CUDA build and physical GPU 1 reserved for this run
CUDA_VISIBLE_DEVICES=1 ./cmlff-lmp water.cmlff cuda setup.in run.in 1 8
# For a CPU check, replace cuda with cpu.
```

Use one rank, fully periodic boundaries, metal units, atomic style and a data file with masses. The example setup file can consist of `read_data water.data`. The trailing numbers map LAMMPS types 1 and 2 to H and O. The run file can use `velocity all create 300 37123 mom yes`, `fix integrate all nve`, `timestep 0.00025` and `run 100` on separate lines. Keep the callback as the only potential. The example supplies total energy and virial, with six components ordered xx, yy, zz, xy, xz, yz. It does not distribute neighbor work across MPI ranks. Existing external MACE, MACE-LES, NEP and qNEP bundles retain their own engines via api.open_model.

## Format and limits

A .cmlff file starts with CMLFF1 and a SHA-256 checksum over the remaining UTF-8 bytes. The numeric records encode periodicity, species count, prior basis width, family code (0 radial, 1 angular, 2 message), hidden width, depth, radial count, core flag, prior cutoff, correction cutoff and atomic number/count pairs. Next come the offset and symmetric pair coefficients, row-major hidden weights and biases, optional message update weights and bias, then output weights. A META JSON record carries source metadata. The checksum detects corruption. It does not identify the publisher. Precision is selected at load time.

The evaluator supports up to four species, radial count times species count at most 32, prior width up to 32, hidden width up to 32 and depth one or two. It requires the fitted composition, neutral closed-shell state, full periodicity or isolation, and a prior without fixed-charge corrections. Unsupported models fail export. A 0.5 Å skin triggers a rebuild at 0.25 Å displacement or on cell change. Small cells enumerate images using reciprocal lattice bounds. The current host neighbor rebuild is quadratic. The runtime caps inputs at 40,000 atoms and 20 million directed edges. It targets compact systems. CUDA fuses descriptor accumulation and analytical pair, force and virial work into separate Thrust passes. Host neighbor construction and transfers remain.

Double uses FP64 throughout. Mixed uses FP32 neural operations with double geometric features, reductions and output gauge. The INT8 experiment rounds weight rows to signed 8-bit levels and evaluates dequantized values in double. It supplies a precision sensitivity test. No packed integer inference kernel is shipped. Check [water evidence](RUNTIME_WATER64.md) before choosing a mode.

## Cached CUDA execution

Starting with rc10, GPU evaluation uploads the Verlet topology at each rebuild, then transfers coordinates and species for each new geometry. CUDA Thrust schedules the dependent passes on the same stream. Returning energies, forces and virials still synchronizes the call. Rebuild the shared library to use this path. The C ABI and existing exports are unchanged. See [measurements and the optional OpenMM comparison](ACCELERATORS.md).
