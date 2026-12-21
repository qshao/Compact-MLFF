# Hybrid V2 on inorganic melts

This [development replay](SALT_PROTOCOL.md) reuses periodic QE labels from MS2–MS4. It excludes the sealed 50% mixture and the old NaCl confirmation set. All 24 NaCl fits reproduced the [earlier comparison](README.md). The other 19 fits include the original pooled MS3 control. Each family was frozen before validation. None qualifies for deployment.

## LiCl–KCl

The training folds selected angular features with formal-charge PME and ridge 0.01, identical to the original pooled model. The adaptive fit selected zero charge response. Relative to local angular features, formal electrostatics reduced force error at every composition. With only two validation frames per composition, precision is limited.

| LiCl fraction | Local force RMSE | Formal force RMSE | Formal P95 | Formal maximum | Energy RMSE (meV/atom) | Static gates |
|---|---:|---:|---:|---:|---:|---|
| 0% | 0.0823 | 0.0605 | 0.1692 | 0.210 | 2.64 | Pass |
| 25% | 0.1222 | 0.0907 | 0.2761 | 0.414 | 4.18 | Pass |
| 75% | 0.1495 | 0.1054 | 0.3191 | 0.411 | 1.51 | Fail |
| 100% | 0.1604 | 0.1256 | 0.3613 | 0.621 | 4.54 | Fail |

Force RMSE is per component in eV/Å. P95 and maximum use atomic vector errors in eV/Å. The aggregate at 25% masks a Li component RMSE of 0.1234. In pure LiCl, chloride has higher error than lithium (0.1338 versus 0.1168). The next data comparison should include both sides of Li–Cl contacts, stratified by shell coordination. This replay cannot establish whether data scarcity or model bias dominates.

## MgCl₂

Eight paired training configurations and two development pairs probe the central Mg force after perturbing distant ions. Formal and adaptive controls coincide because the latter selected zero response. The three-iteration fit won grouped training selection. Two iterations gave almost the same errors. With only two development pairs, the tiny difference in response does not establish superiority.

| Angular model | Force RMSE | Vector P95 | Vector maximum | Energy RMSE (meV/atom) | Paired vector RMSE | Response gain |
|---|---:|---:|---:|---:|---:|---:|
| Local | 0.15072 | 0.4372 | 1.110 | 4.22 | 0.03482 | — |
| Formal PME | 0.18757 | 0.5489 | 0.717 | 8.26 | 0.03820 | Reference |
| Independent dipoles | 0.10622 | 0.3136 | 0.633 | 3.54 | 0.02511 | 34.3% |
| Two iterations | 0.10240 | 0.2994 | 0.436 | 2.32 | 0.01911 | 50.0% |
| Three iterations | 0.10235 | 0.2993 | 0.436 | 2.32 | 0.01912 | 49.9% |

The three-iteration model still exceeds 0.10 eV/Å. Mg contributes 0.1242 and Cl 0.0894 eV/Å per component. Adding iterations alone looks unlikely to address the Mg error. Compare targeted Mg coordination changes against equal-count ordinary frames on new melts.

### CPU screening

All four matched trajectories passed 100 steps at 1 fs and the terminal Mg–Cl force-sign check at 1.65 Å. Each began from the same 96-atom development structure and identical velocity draw. Median step time includes neighbor search, integration and force evaluation, excluding the separate minimum-distance diagnostic. One sequential run per model gives approximate ratios subject to workstation load.

| Model | ms/step | Relative cost | Peak absolute energy excursion (meV/atom) |
|---|---:|---:|---:|
| Formal PME | 67.2 | 1.00× | 0.0113 |
| Independent dipoles | 106.7 | 1.59× | 0.0040 |
| Two iterations | 151.5 | 2.25× | 0.0074 |
| Three iterations | 172.0 | 2.56× | 0.0073 |

Only independent dipoles met both the response and cost limits among induction models. They missed absolute accuracy. The short CPU screens establish neither long-time stability nor LAMMPS GPU performance.

## Reproduce

Use the [pilot environment](README.md#reproduction) and run from the framework root.

```bash
python -m hybrid_v2.verify_salts
python -m hybrid_v2.salts_v2
python -m hybrid_v2.salt_dynamics
```

The verifier re-scores [frozen models](inorganic/freeze.json), checks [validation metrics](inorganic/results.json) and checks [trajectory summaries](inorganic/dynamics.json) for consistency. It does not rerun timing. The latter two commands fit and simulate into a fresh runs/hybrid_v2/inorganic directory. The records are immutable. Use a clean workspace for a new timing run. The temporary design cache may be regenerated from the development bundles.
