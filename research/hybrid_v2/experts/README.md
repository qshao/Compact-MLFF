# MgCl₂ physical experts

The [neighborhood router](../neighborhood/README.md) already activated both ions in the limiting Mg–Cl contact. This study tests whether changing the physics helps. All variants use the full [coupled8](../ionic_response/README.md) charge and dipole solve, formal Ewald energy, fixed core and 702 refitted local coefficients. These are standalone small-cell experts. A sparse routing policy and a speed advantage remain untested.

## Whole-melt development comparison

All 256 original training frames form 128 pairs from 13 melts. Four folds keep whole melts together. Each fold fits the offset and local weights on the other melts with the previous normalized ridge of 0.0001 and signed contact constraints. The control reproduced the archived metrics. These are exploratory results informed by earlier errors on the same archive. Independent confirmation and frozen final labels remain sealed.

Force columns use eV/Å. RMSE uses components, P95 and max use atomic vector norms, and response is the central Mg force-change vector RMSE. Energy RMSE uses meV/atom. Tail wins count improvements among the 246 largest control errors, selected retrospectively.

| Expert | Extra weights | RMSE | P95 | Max | Response | Energy | Tail wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 0 | 0.04778 | 0.14290 | 0.92084 | 0.01686 | 1.380 | — |
| Compression | 9 | 0.04698 | 0.13997 | 0.59156 | 0.01556 | 1.436 | 188 |
| Electrostatic | 0 | 0.04776 | 0.14261 | 0.91641 | 0.01692 | 1.382 | 141 |
| Coordination | 32 | 0.04678 | 0.13934 | 0.89770 | 0.01684 | 1.340 | 202 |
| Combined | 41 | 0.04624 | 0.13756 | 0.71546 | 0.01532 | 1.405 | 199 |

Compression and combined clear all four point thresholds. Both improve component RMSE in all four folds, with slightly higher energy and stiffness errors overall. Compression shifts the maximum to atom 36 in mgcl2-9209-14450-outer. Picking the best prediction per atom with hindsight gives a maximum of 0.55623. That diagnostic needs reference labels and does not define a conservative energy.

## Physical assumptions

- Compression adds three tapered Mg–Cl exponentials, each alone and modulated by each endpoint's coordination. A bounded increase in inverse polarizability damps short-contact response. The fitted coefficients have unrestricted signs. This experiment measures the joint change.
- Electrostatic adds a fixed, bounded coordination bias to the charge stationarity equations. The full reciprocal field couples charges and dipoles. Species totals remain fixed. The small effect applies to this choice of bias only.
- Coordination contracts first through third Cartesian moments of unlike neighbors at two radial weightings, including nonlinear and mixed invariants. Combined applies all three modifications.

The [kernel](../../../src/compact_mlff/physics/ionic_experts.py) includes explicit derivatives of the bias and damping in the energy gradient. The stationary solve supports first derivatives only. Distances, amplitudes and coordination centers are exploratory fixed choices.

## Safety and reproduction

Each melt supplies three distances for each of Mg–Mg, Mg–Cl and Cl–Cl. All five models miss the +0.25 eV/Å separating margin on one of 117 unseen probes. [Direct ASE replay](evidence/contact.json) confirms attraction between Mg atoms 15 and 66 at 1.55 Å on melt 9210. The compression model gives −0.336 eV/Å. These synthetic probes test force direction without DFT. All-data fits satisfy their own constraints. Keep the defaults unchanged. Test a like-ion core and wider contact scans before adaptive deployment.

[Five full fits](evidence/) reproduce cached energies and forces on five frames each. The short Mg–Cl directional derivative discrepancies are below 5e−7 eV/Å. Each [40 fs NVE run](evidence/verify.json) starts from the same training geometry at 1150 K with 1 fs steps. Peak drift stays below 0.016 meV/atom. Longer trajectories and independent melts are still needed.

Use the [Hybrid V2 environment](../README.md) with the original local training, routing and ionic-response archives. Run these stages in order, waiting for each service to complete before the next. Logs and restart files live under runs/hybrid_v2/experts-001. See [fold metrics](evidence/results.json) and [source hashes](evidence/plan.json).

```bash
bash research/hybrid_v2/experts/start.sh cache
bash research/hybrid_v2/experts/start.sh score
bash research/hybrid_v2/experts/start.sh contact
bash research/hybrid_v2/experts/start.sh verify
```

For inference from the repository root with a periodic MgCl₂ ASE Atoms object, no labels are needed.

```python
from hybrid_v2.experts.model import ExpertHybrid

atoms.calc = ExpertHybrid("research/hybrid_v2/experts/evidence/model-compression.json")
forces = atoms.get_forces()
```
