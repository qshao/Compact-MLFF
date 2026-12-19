# CUDA inference and optional cuPotential comparisons

## Upgrade the Compact-MLFF evaluator

The rc15 resident CUDA path specializes widths 8 and 16. See [numerical checks and limitations](RC15.md). Earlier timings below apply to their original builds.

Rebuild [libcompactmlff](RUNTIME.md) in a new directory and point your application to the resulting shared library. Existing C ABI 1 callers and .cmlff files work unchanged. The following example targets an RTX A6000.

```bash
compact-mlff study runtime-build build/rc15 --cuda --architecture 86 --compiler "$(command -v nvcc)"
export CMLFF_LIBRARY="$PWD/build/rc15/libcompactmlff.so"
```

Pass that path to Native or the runtime command. For a dynamically linked LAMMPS callback, ensure the dynamic loader resolves libcompactmlff.so to this build. Verify the path with ldd. The CPU path is unchanged. The CUDA backend caches the directed neighbor indices and periodic shifts. It refreshes them on a cell change, atom count change or displacement of at least 0.25 Å. Between rebuilds it transfers the new positions and species, reconstructs vectors in double precision and uses CUDA Thrust to schedule dependent work without a host barrier after each pass. Retrieving the results remains synchronous. The neighbor list is still constructed on the CPU.

### Paired FP64 measurements

On one RTX A6000, physical GPU 1, the same three archived networks were evaluated using rc8 and the updated library. The 64-water system contains 192 atoms. Each row reports median MD steps per second over five blocks. ASE ran 50 steps per block, LAMMPS ran 200 after 20 warmup steps. Both used 0.25 fs. Compare within a row because the two integrators and timing protocols differ.

| Host and model | rc8 | Cached CUDA | Ratio |
|---|---:|---:|---:|
| ASE radial student | 546.7 | 693.7 | 1.27× |
| ASE angular 16 | 440.7 | 537.2 | 1.22× |
| ASE message 16 | 358.6 | 422.8 | 1.18× |
| LAMMPS radial student | 1,203.3 | 2,255.7 | 1.87× |

Energy, force and stress comparisons included three tuning and four development validation structures, coordinate changes below and above the skin threshold, a periodic shift and a cell change. Across the three neural models, maximum absolute differences from PyTorch were 5.69e-14 eV/atom, 3.56e-14 eV/Å and 5.56e-17 eV/Å³ or smaller. All passed numerical probes. The single-rank LAMMPS callback reproduced the initial force components to 1.1e-14 eV/Å and initial configurational pressures to 3.1e-12 bar. Printed potential energies agreed at sampled steps. These short tests establish computational agreement on the tested inputs. They do not improve the underlying model's accuracy against DFT or establish long-time stability.

## Optional NVIDIA cuPotential experiment

[NVIDIA cuPotential](https://docs.nvidia.com/cuda/cupotential) evaluates classical interactions. This experiment converts a copy of a flexible TIP3P system using the [OpenMM nonbonded plugin](https://docs.nvidia.com/cuda/cupotential/nonbonded-force). It does not add classical forces to a neural potential. The original charge model, bonded terms, group assignments, switching and dispersion correction are retained. The reference uses OpenMM 8.4 Reference double with PME error tolerance 1e-8. The plugin requires CUDA single or mixed precision and in version 0.3.5 requires mesh tolerance 5e-4. The worker explicitly uses Ewald splitting. A separate stock OpenMM mixed CUDA control uses that same tolerance for timing. A second mixed control uses 1e-8.

Use a separate compatible Python 3.12 environment following [NVIDIA installation instructions](https://docs.nvidia.com/cuda/cupotential/install). The tested wheel targets Linux x86-64 with glibc 2.38 or newer, CUDA 13.4 and a compatible driver. Install OpenMM 8.4.0 and the neural extra in the main project environment for the water study. Keep the CUDA 13 plugin outside the project's CUDA 12 environment.

```bash
python3.12 -m venv cupo-env
cupo-env/bin/python -m pip install nv-openmm-plugin==0.3.5 openmm==8.4.0 OpenMM-CUDA-13==8.4.0 numpy==1.26.4
compact-mlff study cupotential water/study.yaml runs/cupo --study runs/search --python "$PWD/cupo-env/bin/python" --gpu 1 --replicate 2
compact-mlff study verify runs/cupo
```

Supply a verified [automatic development campaign](AUTO.md) and the matching stored water configuration. The command uses only tuning geometries, with no new DFT. It launches a logged systemd user service. Wait for its exit before verification. Resume interrupted comparisons with the same arguments and --resume. Use a trusted absolute interpreter or launcher with the required runtime library paths. OpenMM device zero inside the service is the single visible physical device. The code preserves the default physical evaluator. The comparison cannot promote any engine or change a training recipe.

### Observed limits

The original box was too small for the plugin's minimum three cells on each axis. A 2 × 2 × 2 periodic replication provided 512 waters for a scaling test. Replicas supply no new independent data. Each molecule is reassembled before replication and PME exceptions. Recompute old flexible-water inputs if hydrogens were wrapped separately from their oxygen. The physical adapter fingerprint has changed.

The final three-frame comparison used a separate CPU OpenMM Reference calculation for accuracy. An exploratory CUDA 13 double control produced implausible energies and forces on two replicated frames and was excluded. The source of that anomaly remains unresolved. The plugin differed from Reference by up to 3.22e-5 eV/atom and 2.99e-3 eV/Å against numerical limits of 1e-7 and 1e-6 respectively. In three blocks of 20 timed host energy and force calls, median block latency was 0.428 ms for cuPotential and 0.381 ms for matched stock OpenMM. This was a small, sequential comparison with no clear plugin speed advantage. Neither mixed mode met the reference tolerances. No stress or MD speed claim is made for the plugin.
