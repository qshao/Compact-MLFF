# MgCl₂ pilot and ionic modules

Use this guide from a source checkout on Linux with Python 3.11. The optional calculator accepts a saved coefficient file. It needs ASE, NumPy and PyTorch, with no training code, DFT engine or external checkpoint. The research data live in the repository separately from the wheel.

## Check the study

With NumPy installed, run `python research/hybrid_v2/mg_campaign/replay.py`. It checks 303 evidence files, recomputes static metrics and compares timing records. Open [report.html](../../research/hybrid_v2/mg_campaign/report.html) locally for the interactive tables. The recorded GPU timings do not measure your machine.

To install the package and recompute the forces from the coefficients, run these commands from the checkout root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[neural,test]'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_ionic_review.py
python research/hybrid_v2/check_installed.py --workers 2
```

The second check evaluates 16 models on 16 excluded-melt development examples and 24 independent examples each. It rejects differences above 10⁻⁶ eV per cell or 10⁻⁶ eV/Å per atom. The independent examples are evaluation-only. Keep them out of training, selection, offset fitting and stopping rules. Use fresh independent melts to confirm revisions.

## Evaluate one structure

This example reads geometry from the development set and uses the frozen full fit. Its output demonstrates inference. Use the excluded-fold predictions for development errors.

```python
from pathlib import Path
from ase import Atoms
from compact_mlff.physics.mgcl2 import MgCl2Calculator
from compact_mlff.study.storage import read

root = Path("research/hybrid_v2/mg_campaign/evidence")
row = read(root / "training.json")["rows"][0]
atoms = Atoms(numbers=row["numbers"], positions=row["positions"],
              cell=row["cell"], pbc=True)
atoms.calc = MgCl2Calculator(root / "fits/cl_angular-combined/4.json")
print(atoms.get_potential_energy(), atoms.get_forces()[0])
```

The calculator uses FP64 and returns eV and eV/Å. On a configured CUDA host, select a free physical GPU with `CUDA_VISIBLE_DEVICES` before launching Python and pass `device="cuda"` to the calculator. Run one intensive job per physical GPU. The dense solver targets small cells. The [LAMMPS scaling study](../../research/hybrid_v2/mg_campaign/README.md) uses a separate mesh implementation. Neither path establishes variable-cell accuracy, transport properties, chemical reactions or transfer to another salt.

## Code map

| Task | Implementation |
|---|---|
| Build the periodic graph and 702 invariant features | [ionic_basis](../../src/compact_mlff/physics/ionic_basis.py) |
| Load the bundle, cache the cell plan and differentiate energy | [mgcl2](../../src/compact_mlff/physics/mgcl2.py) |
| Solve for induced charge and dipole response | [shared_ewald](../../src/compact_mlff/physics/shared_ewald.py), [ionic_response](../../src/compact_mlff/physics/ionic_response.py) |
| Fit grouped models and constrain short contacts | [projection](../../src/compact_mlff/physics/projection.py), [contact_fit](../../src/compact_mlff/physics/contact_fit.py), [paired](../../src/compact_mlff/physics/paired.py) |
| Measure tail errors, changes in force and liquid structure | [landscape](../../src/compact_mlff/evaluation/landscape.py), [liquid](../../src/compact_mlff/evaluation/liquid.py) |

The calculator assumes a neutral, fully periodic, right-handed MgCl₂ cell with no spin. The short-distance guard rejects separations below 1 Å. Passing it does not establish training coverage. Forces are first derivatives at a fixed cell. For liquid analysis, keep atom order fixed and sample frequently enough for consecutive minimum-image displacements to be unambiguous. The reported MSD uses a single origin and removes center-of-mass drift.

## Research scope and provenance

The [salt series](../../research/molten_salt/README.md), [hybrid experiments](../../research/hybrid_v2/README.md) and [QE optimization record](../../research/qe_acceleration/README.md) describe earlier studies. The original training and engine launchers are historical scripts. They assume local directories, external engines and, in some cases, expired deadlines. Avoid launching them as installation tests. The older reference implementation additionally uses the `latent` extra and imports from `research/molten_salt` and `research`.

The public source snapshot preserves the original Mg campaign manifest separately and records portable source digests for two workstation adapters and the stricter replay script. All 303 evidence digests stay unchanged. The older perturbation study replaces three absolute paths in its QE recipe with relative paths. Its replay checks the exact portable digest against the original receipt identity. The original profile cannot be reconstructed from the public paths alone. The repository excludes engine binaries, third-party model weights, pseudopotentials, scratch directories and the project's sealed final holdout.
