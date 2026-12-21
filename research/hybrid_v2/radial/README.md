# Constrained Mg–Cl radial module

This opt-in MgCl₂ calculator replaces the nine signed Mg–Cl exponentials in the [short model](../perturb/README.md) with a nonnegative cubic basis. The new radial term learns how the two endpoint environments change repulsion. It uses the same 256 training frames and 16 previously examined DFT perturbations. These development data influenced the design. Independent and frozen final labels remain sealed.

## Energy and forces

For each unlike pair counted once, the [module](../../../src/compact_mlff/physics/repulsion.py) evaluates

\[
E_{ij}=\sum_{s\in\{2.15,2.35,2.60\}} (s-r_{ij})_+^3
\sum_{a,b=0}^1 w_{sab} p_a(i)p_b(j),\quad w_{sab}\geq0 .
\]

Distances are in Å and weights in eV/Å³. Each ion counts unlike neighbors with full weight through 2.6 Å and a quintic taper to zero by 3.6 Å. The high-coordination weight rises smoothly from zero to one across counts 3–7 for Mg and 1–4 for Cl. The other weight is its complement. The pair contributes exactly one to both counts throughout its support. Varying just its distance at fixed other distances therefore leaves the two counts unchanged.

At fixed environment the direct pair energy is nonnegative, nonincreasing and convex, with continuous first and second derivatives at the knots. Forces include the derivatives of coordination through all neighbors. Moving a pair in a melt changes other distances too, so the total projected force can still have reversals. The global charge and dipole solve, like-ion guards and existing local basis remain active.

The distance-only variant uses three shared coefficients. The environment variant uses twelve. Dense adds the existing 32 angular terms. The joint fit learns the Mg–Cl core amplitude with a lower bound of 0.05. Other core parameters are unchanged. Fits use the previous ordered contact constraints, ridge penalty and response loss. Each of four folds excludes the evaluated melts from training, including their original frames, contact probes and new perturbations.

## Excluded-melt results

All errors are in eV/Å. RMSE uses components and maximum uses atomic vector norms. The two change columns are RMS errors of signed pair force changes along the radial and neighbor edges of the four DFT experiments. The last column uses the original 256 frames.

| Model | RMSE on 16 probes | Max on 16 | Radial change | Neighbor change | Archive max |
|---|---:|---:|---:|---:|---:|
| Previous short, response loss | 0.04991 | 0.37444 | 0.13126 | 0.00150 | 0.53711 |
| Previous dense, response loss | 0.05034 | 0.43826 | 0.15021 | 0.00072 | 0.57426 |
| Joint pair | 0.04954 | 0.35850 | 0.11920 | 0.00228 | 0.50907 |
| Joint environment | 0.04895 | 0.28333 | 0.08584 | 0.00225 | 0.52421 |
| Joint dense | 0.04986 | 0.40798 | 0.12775 | 0.00217 | 0.57228 |

The environment fit improved radial-change error over the previous response-trained short model on all four melts. The pooled improvement was 34.6%. Its worst probe error fell 24.3%. Neighbor-change error increased. The wider archive's component RMSE rose slightly from 0.04695 to 0.04702. Four probe parents do not establish transfer.

Two controls explain the joint fit. [Keeping the full original core](evidence/control/results.json) pushed most added coefficients to zero and gave a 1.58013 maximum for the environment fit. Joint fitting reduced its core amplitude from 1 to 0.49959. [Removing the first Mg–Cl Gaussian at 1.7 Å](evidence/trim/results.json) raised the maximum to 0.57018. We retained the Gaussian. See [all joint folds](evidence/joint/results.json).

## CUDA inference

Use the [research environment](../perturb/REPRODUCE.md) from the repository root with a periodic neutral MgCl₂ ASE Atoms object. The CPU reference is available with device="cpu" and fused=False. The fused path requires CUDA, Triton and fixed FP64 coefficients. It supports first energy derivatives.

```python
from hybrid_v2.radial.model import RadialHybrid

atoms.calc = RadialHybrid(
    "research/hybrid_v2/radial/evidence/joint/model-environment.json",
    device="cuda:0",
    fused=True,
)
forces = atoms.get_forces()
```

The [Triton kernel](../../../src/compact_mlff/physics/repulsion_cuda.py) combines interpolation, cubic energies and derivatives with respect to distance and both environment weights. PyTorch propagates these derivatives through neighbor geometry. On an RTX A6000 the isolated environment calculation with backward was 3.4–3.8× faster at 2,048 and 65,536 edges. This excludes geometry construction. Synthetic edge derivatives agreed within 9 × 10⁻¹⁴.

[End-to-end timings](evidence/timing.json) include ASE neighbor construction, transfers and forces. Sixteen 96-ion frames ran in randomized order after two warmups. Environment medians were 91.9 ms with PyTorch and 89.1 ms fused, compared with 92.4 ms for the previous short model in the same run. The fused path did not accelerate the pair or dense model at this size. These small timing differences need repeated measurements before making throughput claims.

## Total force and trajectory checks

The [excluded-melt scan](evidence/summary.json) used 13 parents, three pair types and 14 distances per pair. From 1.45 through 1.80 Å every model stayed repulsive. All Mg–Cl and Cl–Cl paths strengthened monotonically on this grid. On one Mg–Mg path the environment and pair models weakened by 0.036 and 0.042 eV/Å, respectively. Dense had no reversals and met every ordering margin. These synthetic overlaps have no DFT labels.

[Fused GPU replay](evidence/verify.json) reproduced the held-melt scores for all nine fits. All three joint models completed 200 velocity Verlet steps at 1 fs from the same 1150 K initialization. Peak total energy deviations were below 0.0156 meV/atom. The environment trajectory took 79.5 ms per step at the median. These trajectories stayed above 2.04 Å and did not exercise the most extreme overlaps.

Use the environment model for further Mg–Cl response research and keep the dense model as the contact-shape reference. We retained the existing framework defaults.

## Reproduction

Use the original local [perturbation campaign](../perturb/REPRODUCE.md) including the training caches, raw QE receipts and feature arrays. Run the following stages in order, waiting for each service to finish. Scan and verify can run concurrently on separate idle GPUs. Outputs are under runs/hybrid_v2/radial-001. The fit stage reproduces the fixed-core control. The joint stage runs both the retained and trimmed Gaussian comparisons.

```bash
bash research/hybrid_v2/radial/start.sh design
bash research/hybrid_v2/radial/start.sh fit
bash research/hybrid_v2/radial/start.sh joint
bash research/hybrid_v2/radial/start.sh bench 1
bash research/hybrid_v2/radial/start.sh scan 0 joint
bash research/hybrid_v2/radial/start.sh verify 1
.venv/bin/python -m hybrid_v2.radial.report
.venv/bin/python -m pytest -q research/hybrid_v2/radial
```

No new DFT calculations are required. The [manifest](evidence/manifest.json) covers trained models, excluded-fold predictions, scan and timing records, and trajectory summaries with restart states. The scope is small-cell inference and numerical screening. Bulk production MD, large-system scaling and fresh independent validation remain open.
