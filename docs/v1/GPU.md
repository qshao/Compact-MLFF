# Optional GPU installations

Complete the [CPU check](../../README.md#first-study) first. Each adapter has separate prerequisites. The commands below describe Linux NVIDIA setups based on earlier workstation builds. The public CI exercises CPU studies. The [rc15 GPU checks](RC15.md) covered native inference and the responsive polar calculator on GPU 1. The external reference engines were not requalified in that test.

## Host and profiles

Use the source repository as your working directory. Keep binaries, pseudopotentials, external environments and machine-specific profiles outside version control. Run the following once, skipping the copy if you already have a working profile.

```bash
export COMPACT_MLFF_ROOT="$PWD"
mkdir -p external runs
cp -n configs/gpu_engines.example.yaml configs/gpu_engines.yaml
nvidia-smi
compact-mlff-reference --help
```

Update the relevant section of [the template](../../configs/gpu_engines.example.yaml) in the local copy. Relative paths resolve against COMPACT_MLFF_ROOT. The two example inputs are small engineering fixtures. Choose an idle physical device 0 or 1. The short probes below use GPU 0 sequentially. Never run two intensive jobs on one device.

## Molecular DFT with GPU4PySCF

Use a separate environment with a compatible CUDA toolkit, driver and tensor libraries. The earlier CUDA 12 setup used these package versions. Check [GPU4PySCF installation notes](https://github.com/pyscf/gpu4pyscf#installation) for compatible CuPy and cuTENSOR versions before installing.

```bash
python3.11 -m venv external/gpu4pyscf
external/gpu4pyscf/bin/python -m pip install pyscf==2.14.0 gpu4pyscf-cuda12x==1.8.1 cupy-cuda12x==14.1.1
external/gpu4pyscf/bin/python -m pip check
external/gpu4pyscf/bin/python -c 'import cupy, gpu4pyscf, pyscf; print(cupy.cuda.runtime.getDeviceCount())'
```

Set pyscf.executable to that interpreter and pyscf.cuda to the CUDA root containing lib64. Set basis, xc, integer charge and spin (2S). Optional grid_level and scf_tol control integration and convergence.

```bash
compact-mlff-reference pyscf examples/gpu/molecule.xyz runs/pyscf-init --gpu 0 --startup-only
```

This initializes the solver and gradient object without SCF. Omit --startup-only and use a new output path for an actual calculation.

## Molecular semiempirical labels with GPU xTB

The adapter needs a compatible CUDA SCC implementation. The research build used xtb-accel revision `df4bd9af49835936135f03557517296d66122c98`. The fork and its build environment are not distributed here. If unavailable, use a stored reference or a single PySCF method. The [standard xTB installation](https://xtb-docs.readthedocs.io/en/latest/setup.html) alone does not establish compatibility.

1. Obtain a compatible build and its matching parameter set from the provider. Set xtb.executable and xtb.parameters to the binary and directory containing param_gfn2-xtb.txt.
2. Set charge and spin consistently with the molecular study. The wrapper requests GFN2 gradients with FP64 GPU SCC.
3. Run `compact-mlff-reference xtb examples/gpu/molecule.xyz runs/xtb --gpu 0`. Check the log for the xtbgpu-scc iteration count, convergence and normal termination. CPU fallback fails the adapter.

## Periodic DFT with Quantum ESPRESSO 7.6

Install NVIDIA HPC SDK, Docker with NVIDIA GPU access and a compatible host driver. Follow the [QE 7.6 GPU build instructions](https://github.com/QEF/q-e/blob/qe-7.6/README_GPU.md). Build the executable against libraries available in the digest-pinned runtime container. Example for compute capability 8.6 and CUDA runtime 12.9, with SDK compilers on PATH, follows. Adjust the architecture and runtime together for your host.

```bash
git clone --recursive --depth 1 --branch qe-7.6 https://github.com/QEF/q-e.git external/qe
(
  cd external/qe
  ./configure --disable-parallel --with-gpu=cuda --with-cuda-runtime=12.9 \
    --with-cuda-cc=86 --enable-openmp --with-scalapack=no \
    F90=nvfortran FC=nvfortran CC=nvc BLAS_LIBS=-lblas LAPACK_LIBS=-llapack
  make -j4 pw
)
image=$(python -c 'import yaml; print(yaml.safe_load(open("configs/gpu_engines.yaml"))["qe"]["image"])')
docker pull "$image"
```

Install matching H and O PBE UPF files from the [QE pseudopotential library](https://pseudopotentials.quantum-espresso.org/) at the configured paths after checking their terms. Verify the element and functional in each header. The adapter mounts pw.x and the job directory into an offline container. Set executable to the actual built file if bin/pw.x is a link. Specify ecutwfc and ecutrho in Ry, kpts as three positive integers and optional conv_thr. gamma_only requires the 1 × 1 × 1 grid.

```bash
compact-mlff-reference qe examples/gpu/periodic.extxyz runs/qe-init --gpu 0 --startup-only
```

Expect an active GPU and zero-step initialization. Review warnings, converge cutoffs and run a separate SCF before using any energies or forces. This profile is fixed-occupation PBE.

## LAMMPS classical water

Use the [LAMMPS GPU package](https://docs.lammps.org/Build_extras.html#gpu) with CUDA, KSPACE and MOLECULE. The earlier setup used 22 July 2025 Update 4. From the project root, set LAMMPS_SRC to an extracted source tree. Replace sm_86 with your architecture.

```bash
cmake -S "${LAMMPS_SRC:?set LAMMPS_SRC}/cmake" -B external/lammps \
  -D BUILD_MPI=off -D PKG_GPU=on -D PKG_KSPACE=on -D PKG_MOLECULE=on \
  -D GPU_API=cuda -D GPU_ARCH=sm_86 -D GPU_PREC=double -D CMAKE_BUILD_TYPE=Release
cmake --build external/lammps --target lmp -j4
external/lammps/lmp -h
compact-mlff-reference lammps examples/gpu/periodic.extxyz runs/lammps --gpu 0
```

Check for lj/cut/coul/long/gpu and pppm/gpu. The adapter uses an orthorhombic flexible water cell longer than twice its cutoff. This standalone calculator is separate from the study method list.

## Native model fitting

Use a separate ML environment with Compact-MLFF installed. The current adapters target periodic water. Confirm a CUDA-enabled PyTorch installation with `python -c 'import torch; assert torch.cuda.is_available()'` before fitting MACE.

- **MACE**. Follow [MACE installation](https://mace-docs.readthedocs.io/en/latest/guide/installation.html) and install `python -m pip install mace-torch==0.3.17`. Check `python -c 'from mace.cli.run_train import main'`. The worker uses the active interpreter. Set family to mace.
- **MACE-LES**. Use the same stack plus a separately authorized LES installation with VCS metadata matching `fadfb0ca3b89ed371e5de6b383f4425defabd4a8`. Check `python -c 'from compact_mlff.backends.les import check_les_environment; print(check_les_environment())'`. Use family mace_les and the supplied charge-only YAML. The upstream license remains unresolved. No LES code or weights are included.
- **NEP and qNEP**. Install Calorine in the ML environment and build [GPUMD](https://gpumd.org/installation.html) with compatible CUDA and C++ compilers. The pinned research revision is 5.9.1. Both model families use the same executables.

```bash
python -m pip install calorine
git clone --depth 1 --branch v5.9.1 https://github.com/brucefan1983/GPUMD.git vendor/GPUMD
make -C vendor/GPUMD/src -j4 CUDA_ARCH=-arch=sm_86 nep gpumd
test -x vendor/GPUMD/src/nep && test -x vendor/GPUMD/src/gpumd
```

**qNEP qualification.** Training additionally requires a local runs/p0/capabilities.json with a passed upstream force and energy check and digests matching both executables. The public repository does not ship that workstation receipt or its generator. An ordinary build supports the NEP path only until this qualification is completed. Never copy a receipt from another installation.

## Submit a study

The molecular template uses both GPU4PySCF and GPU xTB. To use PySCF alone, remove the approximate method before planning. Inspect generated settings, including the template basis override. Confirm systemd user services remain available after logout and use persistent storage.

```bash
compact-mlff study init molecule --example molecule
compact-mlff study plan molecule/study.yaml
compact-mlff study submit molecule/study.yaml runs/molecular --gpu 0
compact-mlff study status runs/molecular
```

Keep the service receipt and disk log. Resume only an interrupted study with unchanged software and inputs using the same submit command with --resume. Verify completed evidence with `compact-mlff study verify runs/molecular`. Successful single-point outputs contain result.json and reference.extxyz in eV and eV/Å. Startup receipts have no labels.
