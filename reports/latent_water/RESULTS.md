# Learned dispersion on 64 periodic waters

**PARTIAL · engineering study only · 2026-12-19.** The learned periodic dispersion term works and contributes beyond the local cutoff. We found no compelling speed or force accuracy advantage over the matched 4 Å local model. All results are development measurements. No existing model or release gate changed.

## What changed in the model

The [model guide](../../docs/v1/LATENT_WATER.md) defines the Gaussian-damped inverse powers, common encoder, losses and usage. The comparison uses 32 hidden units and a 4 Å cutoff unless specified. The local6 model uses 6 Å. Charge and dispersion add one component at a time. Both uses the two together. Full adds learned exponential repulsion. Small reduces width to 16, cutoff to 3.5 Å and dispersion rank from two to one. Finite changes full to switched 8 Å dispersion. Guided trains full with auxiliary D3(0) targets.

## Results

| Model | Energy RMSE (meV/atom) | Force RMSE (eV/Å) | Cached E+F (ms) | NVE steps/s | ΔE (meV/atom) | Final K | OH check |
|---|---:|---:|---:|---:|---:|---:|---|
| local6 | 112.80 | 0.98437 | 8.22 | 13.81 | -0.0521 | 510.6 | True |
| local | 110.47 | 0.69270 | 8.16 | 26.99 | -0.1393 | 499.4 | True |
| charge | 106.53 | 0.69122 | 36.79 | 14.16 | -0.1268 | 488.2 | True |
| dispersion | 109.87 | 0.69268 | 36.11 | 14.37 | -0.1389 | 499.1 | True |
| both | 105.97 | 0.69119 | 61.34 | 11.18 | -0.1262 | 487.8 | True |
| full | 129.01 | 0.71629 | 63.98 | 17.81 | -0.1520 | 507.0 | True |
| small | 131.54 | 0.74831 | 61.12 | 10.31 | -0.1037 | 462.6 | True |
| finite | 129.02 | 0.71631 | 45.80 | 0.98 | -0.1520 | 507.0 | True |
| guided | 126.45 | 0.72105 | 64.08 | 10.68 | -0.1560 | 509.0 | True |

The force error is per Cartesian component. Adding dispersion alone changed it by less than 0.00002 eV/Å. Combining electrostatics and dispersion lowered energy RMSE by 4.50 meV/atom relative to local. Most of that change also appeared with electrostatics alone. Four validation frames and one training seed cannot establish a transferable improvement. The full and guided fits both had higher force RMSE than the local control.

## Numerical consistency

Across nine fits, the largest absolute errors for one coordinate and one normal strain at step 1e-5 were 2.89e-9 eV/Å and 9.46e-11 eV/Å³. The tolerances were 2e-6 and 1e-7 respectively. Each was also evaluated at 1e-4. Synthetic checks include direct periodic images, shear, symmetry, nonzero gradients through the heads and an interaction between waters beyond local range.

On the first validation box the full model's learned dispersion was −7.883 meV/atom with explicit reciprocal Ewald. At fixed weights, PME differed by 0.00000462 meV/atom and at most 1.06e-7 eV/Å per force component. Switching to 8 Å finite dispersion changed it by +0.247 meV/atom and at most 0.000813 eV/Å. This evaluates the numerical solver on one geometry. The decomposition has no independently validated physical meaning.

## Dynamics and timing

ASE Velocity Verlet with FP64 PyTorch GPU forces started from the first validation frame at 300 K, seed 37123, with center-of-mass motion removed. Two warmup steps preceded three consecutive five-step NVE blocks at 0.25 fs. The rate covers the three blocks. ΔE spans all 17 steps, just 4.25 fs. Every endpoint preserved the initial O–H assignments, but temperatures rose to 463–511 K. This test cannot establish stable water dynamics or production accuracy.

Cached E+F reports the median of six synchronized blocks of five calls on identical coordinates, after warmup, alternating model order. See [paired timings](paired_ms.json). Original sequential timings in [audit](audit.json) were noisy even for identical architectures. The paired full and guided times agree within 0.2 ms. MD rates came from the earlier separate sequential experiment, include CPU neighbor construction every step and are too noisy for precise ranking. No native LAMMPS timings are implied.

The 4 Å local graph had 4,554 directed edges versus 15,870 at 6 Å. Separate median host graph construction times were 14.7 ms and 56.8 ms respectively, versus 925 ms for the 8 Å list including periodic images. [Host measurements](graph.json) used three repeats after one warmup. The finite case is limited by this list construction. The principal next performance experiment is to reuse native neighbor lists and avoid rebuilding mesh work for each call, while retaining parameter derivatives.

## Evidence and reproduction

The canonical CP2K revPBE0-D3 training and validation exports provided 16 and four configurations respectively from the existing 1,270/158/160 split. The historical final holdout remained closed. The [protocol](protocol.json) contains input hashes, IDs, settings, versions and source hashes. Checkpoints, logs and trajectories are retained under runs/latent/study. The [completion record](complete.json) links each fit and benchmark by hash. GPU 1 was an RTX A6000 with driver 620.70.06, PyTorch 2.5.1+cu124, ASE 3.29.0 and torch-pme 0.6.0. Peak allocated PyTorch GPU memory in the training study was 168,468,992 bytes.

The workstation used the unpacked torch-pme wheel in runs/latent/lib. The source checkout for the project wheel was local commit 076c1ca. Commands below completed successfully. The persistent launcher invokes the training command documented in the guide.

```bash
bash runs/latent/launch.sh study
bash runs/latent/paired.sh paired
export PYTHONPATH="$PWD/runs/latent/lib:$PWD/src"
.venv/bin/python -m pytest -q tests/test_latent.py
.venv/bin/python examples/latent_water_audit.py data/normalized/water_v1 runs/latent/study
```

The audit was also exercised using the unpacked project wheel. Eleven dedicated tests passed. The source checkout passed all 42 tests across test_latent.py, test_resident.py and test_runtime.py. No experimental property, independent state point or long-duration sampling has been validated.
