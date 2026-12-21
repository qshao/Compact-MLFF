# MS8 · Prospective additions at a fixed label budget

December 21, 2026. This is a development comparison. Preserve the [automated study](MS75_MS8.md) and all sealed confirmation labels. No automatic promotion or additional round follows this experiment.

## Frozen design

Compare the original 256 training configurations against two separate fits with eight more labels each. Use identical chemical modules, regularization, and contact constraints for the three fits within a family. The primary family uses the all-training MS7.5 choice. The earlier MS7 choice is a sensitivity control. Refit the weights and offset using only that arm's data. Use direct Ewald for the Mg formal reciprocal energy and its derivatives throughout this comparison. Apply the 0.25 eV/Å separating-force floor on the original training probes in every fit. Keep the pipeline results distinct from the older mesh-based results.

* NaCl targets are eight previously selected short contacts. Ordinary controls are their unmodified MD parents.
* MgCl₂ targets are four parent and outer-shell pairs. For each melt choose two unmodified snapshots, one in each half of production, maximizing separation from existing training times subject to a 250 fs minimum. Keep at least 500 fs from the targeted parent and the other control.
* The primary NaCl endpoint is the largest atomic error on the new stress frames. The MgCl₂ endpoint is vector RMSE in the change of the central Mg force on outer perturbation. Require lower error than both baseline and ordinary expansion, and improvement over ordinary on at least two of the three starts. Require ordinary force RMSE and P95 to stay within 5% of baseline and retain the engineering accuracy gates. Report all failures. Report improvement from baseline per successful QE GPU-hour alongside actual time by arm. A retry makes the clean time comparison ineligible. These exploratory thresholds are local decisions for this pilot.

## Independent evaluation

Generate three new MACE-MPA-0 starts per salt at 20 ps using the original liquid screens. NaCl seeds 7801–7803 span 1150 K nominal density, 1350 K at 95% and 1250 K at 105%. MgCl₂ seeds 9301–9303 use 1150 K. Take the 12.5 and 17.5 ps snapshots without ranking or relaxation, and one matched stress frame for each. NaCl cycles Cl–Cl 2.60 Å, Na–Cl 2.075 Å and Na–Na 2.00 Å across states and times. MgCl₂ keeps the inner environment fixed and perturbs the outer ions. These 24 frames are exclusively for evaluation and never enter fitting or offset selection. They are distinct from the final project holdouts. Opening them makes this a development test only.

The campaign uses 32 new training labels and 24 evaluation labels, each a single-point GPU QE 7.6 calculation. Use the verified Davidson workspace of four and minimal disk output with the original cutoffs, PAW files and 1e-10 Ry SCF tolerance. Require convergence, identity, atom order, geometry and independent XML checks. Separate acquisition costs from evaluation costs.

## Workstation execution

The [launcher](ms8/start.sh) runs persistent services with logs under runs/hybrid_v2/ms8-prospective-001. The sample tasks use one GPU each. The two label workers share a queue with exclusive GPU leases and frame locks. They resume from audited results. CPU evaluation waits for training completion, freezes fits, then scores separate evaluation records. Each fit is a research candidate. Keep original plans immutable.
