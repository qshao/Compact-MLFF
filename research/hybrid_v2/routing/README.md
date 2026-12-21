# Learning when to refine MgCl₂ during molecular dynamics

The [adaptive model](../adaptive/README.md) now supports a trained decision at each time step. The calculator takes atomic positions, periodic cell and species. It needs no reference calculator, DFT labels, file of previous errors or prior heavy prediction. The three compact bundles below contain the router calibration and matching physical fit. Switching bundles during a trajectory would change the energy function. Choose one before starting.

## Run from the workstation checkout

Use the original Hybrid V2 environment. The calculator returns energy in eV and forces in eV/Å. This is a 96-atom small-cell development study. Replace the example input with a neutral periodic MgCl₂ structure from the intended domain.

```bash
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
export COMPACT_MLFF_ROOT="$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python - <<'PY'
from ase.io import read
from hybrid_v2.routing.model import LearnedHybrid
a = read("runs/hybrid_v2/train256/datasets/mgcl2/train-256.extxyz", index=0).copy()
a.info.clear()
assert a.calc is None
a.calc = LearnedHybrid("research/hybrid_v2/routing/evidence/model-20.json")
forces = a.get_forces()
print(a.get_potential_energy(), (a.calc.gate > 0).sum(), len(a))
PY
```

## How training and inference differ

1. The [nested training replay](prepare.py) partitions 128 matched training pairs from 13 melts into four folds. For outer fold A, targets on inner fold B come from models trained without either A or B. The target is light minus fully coupled squared atomic vector error. Negative values mean the heavy model did worse. Full-data demonstration bundles use ordinary out-of-fold targets. The same offset, repulsion and contact conventions apply as in the earlier study.
2. The [benefit predictor](../../../src/compact_mlff/physics/benefit.py) uses separate ridge fits for Mg and Cl. Targets are clipped to ±0.05 (eV/Å)² during router training to limit outlier leverage. Features include local radial environment counts, angular asymmetry, electrostatic potential, dipole residual and light dipole magnitude. No force labels enter these features. The predicted gain is a signed regression score, not a probability or error bound.
3. For each budget a training-only quantile sets the activation threshold. The controller targets average active fractions. It avoids rank-based switching between atoms at individual steps. A quintic transition gives zero gate below threshold, with vanishing first and second derivatives at both ends. Only positive-gate ions enter the joint refinement solve. The shared field remains global.
4. [Joint fitting](score.py) compares transition widths of one and three training-score standard deviations. For each width it jointly optimizes the energy correction amplitude in [0,1], all 702 local coefficients and the energy offset. It solves the contact-constrained ridge problem along the amplitude path with a quadratic dual correction and minimizes the training objective. The predictor and threshold stay fixed during this step. The local response and gate derivatives are included in the final forces.

## Four-fold development results

| Target | Active | Ions per frame | Force RMSE | Mg response | Worst atom | Median CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Light | 0% | 0 | 0.05312 | 0.02231 | 0.87510 | 376.5 |
| [10%](evidence/model-10.json) | 9.98% | 1–19 | 0.05309 | 0.02275 | 0.89094 | 432.8 |
| [20%](evidence/model-20.json) | 20.04% | 11–27 | 0.05301 | 0.02272 | 0.89322 | 442.9 |
| [30%](evidence/model-30.json) | 30.18% | 24–32 | 0.05265 | 0.02192 | 0.88651 | 451.4 |
| Full coupling | 100% | 96 | 0.04778 | 0.01686 | 0.92084 | 487.0 |

Errors are in eV/Å. Light and full accuracy use the matching [previous controls](../adaptive/RESULTS.md). [Timings](evidence/timing.json) are fresh, interleaved, single-thread CPU medians over eight frames after warm-up. The measured learned calls include the ASE calculator interface while controls use the underlying predictor. These small samples do not establish LAMMPS or GPU speed. The three learned bundles reproduced the force and energy design on all eight frames with the reference calculator removed.

The [fold records](evidence/results.json) include gate parameters, activation, contact minima, tails, stiffness, energy and response. All three pass the energy, force RMSE and P95 limits. All fail the 0.8 eV/Å maximum at Cl 62 of mgcl2-9207-13450-outer. No model is promoted.

## What the score learned

At 20%, full coupling gave lower atomic error for 75.4% of selected ions. Their mean squared-vector error reduction was 0.003319 (eV/Å)², compared with 0.001599 for random selection with matching counts per frame. [Matching the species counts too](evidence/diagnosis.json) raises the random expectation to 0.003234. The router selects 60.05% of Mg and 0.037% of Cl. Most of the apparent advantage comes from species identity.

Using the selected ions to substitute independent heavy predictions after the fact gives a diagnostic RMSE of 0.05099. The actual conservative 20% fit reaches 0.05301. A full-system heavy prediction for one ion depends on all other ions. A reduced solve changes neighbors and introduces switch derivatives. Consequently the training proxy overstates the gain from the actual decision. The next target to test is the change in local neighborhood loss from activating a group of ions in the **reduced** solve, including gate forces.

### Exploratory species-balanced control

After the initial analysis, the [20% within-species control](evidence/control.json) calibrated a threshold for each species on training folds. The control used the same profile objective and widths. It activated 19.93% of Mg and 20.41% of Cl, for 20.25% overall. Compared with pooled 20% routing, maximum error fell to 0.88332 and Mg response error fell to 0.02246 eV/Å. Force RMSE rose to 0.05311 eV/Å. This post-hoc comparison on the same folds provides no independent confirmation. It does not meet the maximum error limit.

## Numerical checks

The [NVE paths](evidence/dynamics.json) start from one training geometry at 1150 K with identical initial momenta. At 1 fs, 40 steps yielded 15, 14 and 7 changes of active status for the respective budgets. Peak energy excursions were below 0.016 meV/atom. The 20% model also completed 80 half-femtosecond steps with 0.00392 meV/atom peak excursion. Directional finite-difference checks were within 4 × 10⁻⁸ eV/Å. These are short stability diagnostics. The independent final holdouts remain sealed.

## Reproduction

Use the original 256-frame archives, Jacobians, prior adaptive and ionic response caches. The launcher uses CPU services, with logs and checkpoints in runs/hybrid_v2/routing-001. Submit absent units only. The fit service uses 15 CPU workers. After score and dynamics finish, verify the bundles and run the diagnostics.

```bash
for task in prepare features fit score dynamics; do
    bash research/hybrid_v2/routing/start.sh "$task"
done
# After the main services finish
.venv/bin/python -m hybrid_v2.routing.verify
.venv/bin/python -m hybrid_v2.routing.diagnose
bash research/hybrid_v2/routing/start.sh balanced
bash research/hybrid_v2/routing/start.sh control
.venv/bin/python -m pytest -q research/hybrid_v2/routing
```
