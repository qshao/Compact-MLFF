# Routing MgCl₂ response by neighborhood

This experiment asks whether spending refinement work on an Mg-centered group improves the forces in and around that group. It follows the [atomwise router](../routing/README.md) using the same 128 training pairs, four whole-melt development folds and internal controls. No new DFT or final holdout records were used. These are opt-in small-cell research models.

## Results

| Budget | Active ions | Mg active | Cl active | Force RMSE | Mg response | Worst atom | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [10%](evidence/model-10.json) | 10.31% | 7.92% | 11.51% | 0.05311 | 0.02230 | 0.89551 | 408 |
| [20%](evidence/model-20.json) | 19.83% | 15.58% | 21.95% | 0.05312 | 0.02232 | 0.89543 | 414 |
| [30%](evidence/model-30.json) | 30.10% | 23.91% | 33.19% | 0.05309 | 0.02229 | 0.89184 | 438 |

Errors are in eV/Å. Force RMSE uses components. Response is vector RMSE of the central Mg force change after displacing the outer shell. The maximum is an atomic vector norm. All [three candidates](evidence/results.json) failed the 0.8 maximum limit. Each passed the pointwise energy, force RMSE and P95 limits. No candidate was promoted.

At the 20% budget, the atomwise model activated 60.05% of Mg and 0.037% of Cl. Its force RMSE, response and maximum were 0.05301, 0.02272 and 0.89322. Neighborhood routing increased chloride participation, with a 1.8% reduction in Mg response error, a 0.2% increase in average force error and a slight increase in the worst error. The light baseline already reached 0.02231 on response. Across all three matched budgets, the CPU timing differences were within 3% in this small sample. The [timings](evidence/timing.json) are interleaved ASE medians after warm-up on eight 96-atom geometries, with labels stripped and numerical parity checked against the regression arrays.

### Why the worst error remains

The [contact diagnosis](evidence/diagnosis.json) uses the shortest Mg–Cl pair in the pool, 1.95469 Å on mgcl2-9207-13450-outer. The 20% router chose center 42 alone here. Both Mg 42 and Cl 62 received gate 1 before scaling the total correction by the fitted amplitude. In the final fold model the respective errors were 0.88203 and 0.89543. With the original light weights frozen, the unscaled single-shell correction moved them from 0.85694 and 0.87510 to 0.86842 and 0.87258. This counterfactual isolates the intervention from refitting. Detection alone does not fix this case.

A selected shell includes only nearby Mg sites. If only one Mg participates, the species-wise charge conservation constraint forces that site's charge increment to zero. Its dipole can still change. A useful follow-up would isolate short-range repulsion and damping on compressed pairs, with the same force tails and response checks.

## Training and execution

1. [Probe](probe.py) each of the 32 Mg centers in each of 256 configurations. For each of 8,192 interventions, the center and ions within 2.6 Å get full refinement and a quintic taper reaches zero at 3.6 Å. Differentiate the reduced-solver energy change including the shell-weight derivatives. No labels enter these calculations.
2. [Calculate the target](fit.py) from the excluded-melt light force error e and the change in force d from that one shell. Sum −2 e·d − |d|² over neighboring atoms with unit weight through 3.6 Å and a taper to zero at 4.5 Å. Divide by the count of active ions. This is a signed improvement in local squared force error per active ion, under fixed light coefficients. Each inner prediction also excludes the outer test melts. The actual joint solve for overlapping shells is nonlinear.
3. Regress this target on the center's invariant descriptors and the shell-weighted mean descriptors plus shell weight sum. Training clips target magnitudes at 0.05 (eV/Å)². The threshold uses training geometries only, counting each covered ion once. At runtime the gate is one minus the product of inactive weights across covering centers. The smooth union avoids double counting and allows a completely inactive frame. At 20%, active counts ranged from zero to 53 per frame and 14 frames used no refinement. Budget percentages are averages, not caps.
4. [Fit](score.py) widths and amplitudes with the local coefficients and offset under the original contact constraints. Evaluate on whole melts. At 20%, roughly half of the selected individual probes reduced the local error. The mean signed gain was +0.000085 versus −0.000222 for a random same-count choice of centers within frames. These single-intervention values do not measure the improvement of the combined model.

The [NVE checks](evidence/dynamics.json) used one training start with matched velocities at 1150 K and no reference labels. The 20% model changed ion activity 57 times in 40 fs. Its peak excursion was 0.01574 meV/atom at 1 fs and 0.00395 at 0.5 fs. All three 1 fs runs completed and directional gradient discrepancies were below 1.5 × 10⁻⁸ eV/Å. No long-time stability, transport or GPU performance claim follows.

## Try a model

From the original workstation checkout, use the environment below. The calculator accepts neutral periodic MgCl₂ with the shortest cell height greater than 9 Å. Tested only on the development domain. The calculator reads geometry and species, with no labels or reference model at inference.

```bash
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
export COMPACT_MLFF_ROOT="$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python - <<'PY'
from ase.io import read
from hybrid_v2.neighborhood.model import NeighborhoodHybrid
a = read("runs/hybrid_v2/train256/datasets/mgcl2/train-256.extxyz", index=0).copy()
a.info.clear()
assert a.calc is None
a.calc = NeighborhoodHybrid("research/hybrid_v2/neighborhood/evidence/model-20.json")
print(a.get_forces().shape, a.get_potential_energy(), sum(a.calc.gate > 0))
PY
```

For reproduction, retain the original routing-001 nested light predictions and design arrays. Submit only absent services. The two parallel CPU stages use 16 and 15 workers sequentially. Artifacts and logs are under runs/hybrid_v2/neighborhood-001. Run the diagnosis after scoring completes.

```bash
for task in probe fit score verify dynamics; do
    bash research/hybrid_v2/neighborhood/start.sh "$task"
done
# After the scoring service completes
.venv/bin/python -m hybrid_v2.neighborhood.diagnose
.venv/bin/python -m pytest -q research/hybrid_v2/neighborhood
```
