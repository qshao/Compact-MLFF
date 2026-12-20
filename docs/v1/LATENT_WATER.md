# Learned dispersion in periodic water

This optional research module tests whether a compact local network can use a shorter cutoff when explicit long-range terms carry part of the interaction. It uses PyTorch and ASE. The native LAMMPS runtime cannot load these checkpoints.

## Hybrid water extension

The [source-only research extension](../../research/latent_water/README.md) builds on this module. Its [hybrid](../../research/latent_water/HYBRID.md) takes atomic species, Cartesian positions in Å and periodic cell vectors. It derives local directions and coordination, continuously mixes ordinary, distorted, coordination and close-contact expert energies, and adds flexible O–H bonding, angle, learned electrostatic and dispersion terms. Forces include the dependence of the latent variables on coordinates. Predicted charge weights are centered across the periodic box. They are not supervised atomic populations. The model has no independent field input, induced dipole solver or general ionic species support.

The [matched LAMMPS study](../../research/latent_water/MATCHED_MD.md) uses a Python callback with a binned neighbor list, periodic image shifts and CUDA graph replay. Its wall times include integration and list rebuilds. The [fixed-neighbor comparison](../../research/latent_water/RICH.md) times a different workload. The [initial model study](../../reports/latent_water/RESULTS.md) and [precision experiments](../../reports/latent_precision/README.md) cover earlier architectures.

## Run the experiment

Use Python 3.11 from the source tree. The numerical tests use synthetic geometries and need no external data.

```bash
python -m pip install -e '.[latent,test]'
python -m pytest -q tests/test_latent.py
```

The comparison requires the canonical water_v1 dataset prepared by the reference pipeline. The runner verifies the original train and validation file hashes, configuration IDs and training gauge. It rejects replacement files. Source labels are CP2K revPBE0-D3 from [Cheng and collaborators](https://github.com/BingqingCheng/ab-initio-thermodynamics-of-water). Data and trained parameters remain local.

```bash
python -m compact_mlff.latent data/normalized/water_v1 runs/latent_cpu --train 2 --valid 1 --epochs 1 --steps 1
python examples/latent_water_audit.py data/normalized/water_v1 runs/latent_cpu
```

For the workstation GPU 1 comparison, run the following in a persistent job with a disk log. The D3 option adds one supervised candidate. Omit it to avoid that dependency.

```bash
python -m pip install dftd3==1.7.0
CUDA_VISIBLE_DEVICES=1 python -m compact_mlff.latent data/normalized/water_v1 runs/latent/study --gpu 1 --d3
python examples/latent_water_audit.py data/normalized/water_v1 runs/latent/study
```

Rerun the identical training command to resume from the last completed epoch. Use a new directory for any protocol change. The default study uses 16 training frames and four validation frames, seed 37123, five epochs and one configuration per Adam update. No final evaluation file is opened. Each candidate saves optimizer progress, a reloadable checkpoint, validation metrics, a trajectory endpoint and numerical and timing records. The audit checks file hashes, compares dispersion kernels on the same weights and reports nondominated validation errors and MD throughput among endpoints that retain water connectivity. This exploratory ranking cannot qualify a model.

## Calculate energies, forces and stress

```python
from ase.io import read
from compact_mlff.latent.experiment import load_calculator

atoms = read("data/normalized/water_v1/mace/valid.xyz", index=0)
atoms.calc = load_calculator("runs/latent/study/full/model.pt")
print(atoms.get_potential_energy(), atoms.get_forces()[0], atoms.get_stress())
```

Units are eV, eV/Å and ASE stress in eV/Å³. Use neutral stoichiometric H/O systems with full three-dimensional periodicity. The calculator checks geometry and composition, without requiring predefined bonds. It rejects contacts below 0.35 Å. Use separate calculator instances for concurrent runs.

## Model and conventions

* The shared encoder pools 16 radial Gaussians and vector moments per neighbor species. It uses the squared vector norms as rotational invariants. Two SiLU layers feed a local energy, mean-centered latent charges, positive dispersion factors and bounded Born–Mayer parameters. The repulsive pair sum has a smooth local cutoff and remains finite at zero. No collision safety is assumed.
* Dispersion uses the negative dot product of positive factors on each pair, multiplied by the Gaussian-damped kernel P(3, r²/(2σ²))/r⁶ with σ = 1.25 Å. P is the regularized lower incomplete gamma function. The electrostatic kernel is erf(r/(√2 σ))/r with σ = 1 Å. Smearing is part of the model. The omitted singular short-range complements are intentionally absent. The local network fits the remaining energy.
* [torch-pme](https://github.com/lab-cosmo/torch-pme) 0.6.0 supplies both reciprocal solvers, self subtraction and the finite dispersion zero mode. PME uses a 0.65 Å mesh parameter and six interpolation nodes. Explicit Ewald uses a 0.95 Å wavelength parameter. The finite alternative sums dispersion over all images within 8 Å with a quintic taper over the last Å. It keeps PME electrostatics enabled when charges are present. Finite and reciprocal dispersion are different models. Test convergence for other cells, especially near discrete mesh changes.
* Autograd differentiates the total through every environment-dependent parameter and through simultaneous strain of positions and cell. The energy includes the train-only reference shift and a training residual mean correction. The latent components are not independently identifiable physical observables.
* The training loss is force-component MSE plus four times per-atom energy MSE, in the units above. The guided variant adds 100 times the dispersion energy-per-atom MSE and ten times the dispersion force MSE against the framework's finite D3(0) evaluator. D3 is auxiliary supervision only. Its damping, higher powers and truncation differ from the learned kernel. No D3 correction is added to the total labels or predictions.

The module has no production acceptance, independent generalization, reactive chemistry or thermodynamic property claim. Repeated timing blocks measure execution variability within one short trajectory. Different models follow different trajectories. A comparison with native CUDA LAMMPS requires a separate implementation and parity checks.

## Precision for inference

Load each mode from the same unmodified checkpoint. The default stays FP64. The precision option is for the PyTorch calculator only. It does not alter fitting, the upstream MACE-LES backend or LAMMPS.

```python
from compact_mlff.latent.experiment import load_calculator

calc = load_calculator("runs/latent/study/full/model.pt", precision="mesh32")
```

| Option | Neural descriptors and heads | Periodic solver | Local pair distances |
|---|---|---|---|
| fp64 | FP64 | FP64 | FP64 |
| neural32 | FP32 | FP64 | FP64 before conversion |
| mesh32 | FP64 | FP32 | FP64 |
| fp32 | FP32 | FP32 | FP32 |

With neural32, repulsion uses the original FP64 distances and the local atomic energy sum uses FP64. With mesh32, charge centering and periodic coordinates use solver precision. This option is a control with no effect on a purely local model. In all modes, ASE positions, neighbor selection, strain input, energy gauge restoration and integration remain double precision. The fp32 mode casts absolute coordinates before pair subtraction, which may amplify cancellation for unwrapped coordinates. Keep positions near the simulation cell and check translation sensitivity for your intended coordinate range.

After training, compare matched checkpoints from the source tree. Use a fresh output directory. For a workstation GPU, replace the CPU flag with `--gpu 0` or `--gpu 1` and set CUDA_VISIBLE_DEVICES to that physical index. The default GPU index is 1. Use one idle device under its exclusive lease. The comparison disables TF32. The study uses four validation frames and a separate 17-step NVE smoke check starting from the first one. Timings include energy and conservative forces on a prepared graph, excluding list creation, CPU transfers and MD integration. Each mode gets three warmup calls, then eight five-call blocks in alternating order. The GPU timer synchronizes each block. Model-level results are saved after each completed case. Rerunning the identical command resumes at the next missing model.

```bash
python examples/latent_precision.py data/normalized/water_v1 runs/latent/study runs/latent/prec_cpu --cpu
python examples/latent_precision_report.py runs/latent/prec_cpu
```

Inspect force and stress deviations as well as speed. Small differences from FP64 do not imply agreement with reference chemistry. The short trajectories cannot establish long-term stability.
