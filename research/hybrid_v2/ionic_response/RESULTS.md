# Four-fold MgCl₂ development results

The response column is central Mg force-change vector RMSE. Force RMSE uses individual components. Maximum and P95 use atomic vector norms. Force units are eV/Å, stiffness units are eV/Å² and energy units are meV/atom. Wins count folds with lower response error than the three-iteration baseline.

| Mode | Response | Force RMSE | P95 | Maximum | Stiffness | Energy | Wins | CPU ms | Failed point gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| coupled8 | 0.016860 | 0.04778 | 0.14290 | 0.92084 | 0.03502 | 1.380 | 4 | 662.4 | max |
| coupled2 | 0.017406 | 0.05151 | 0.15349 | 1.06913 | 0.04105 | 1.381 | 4 | 623.8 | max |
| dipole | 0.022311 | 0.05309 | 0.16026 | 0.87435 | 0.03811 | 1.511 | 4 | 637.0 | max |
| three | 0.022312 | 0.05309 | 0.16023 | 0.87436 | 0.03811 | 1.511 | — | 545.9 | max |
| direct | 0.022876 | 0.07760 | 0.22481 | 0.84423 | 0.04645 | 3.136 | 1 | 441.1 | max |
| uncoupled2 | 0.024698 | 0.06119 | 0.18836 | 1.18307 | 0.04648 | 1.747 | 0 | 644.3 | max |
| local | 0.035209 | 0.09415 | 0.27500 | 2.89051 | 0.11852 | 2.380 | 0 | 43.2 | max |
| charge2 | 0.036149 | 0.11560 | 0.34401 | 1.18774 | 0.07150 | 4.772 | 0 | 634.2 | max, rmse |
| formal | 0.051726 | 0.15096 | 0.45725 | 1.40566 | 0.08061 | 5.820 | 0 | 410.6 | energy_meV_atom, max, p95, rmse |

[Methods and limitations](README.md) · [Fold data](results.json) · [Single-point timings](timing.json)
