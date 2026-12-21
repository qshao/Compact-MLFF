# Adaptive hybrid results

Whole-melt development folds on MgCl₂. Forces are in eV/Å. Time is median CPU milliseconds per energy and force call on 96 atoms. Active percentage counts every ion with a positive gate, including partial activation.

| Variant | Active | Force RMSE | P95 | Worst | Mg response | CPU ms | Failed gates |
|---|---:|---:|---:|---:|---:|---:|---|
| light | 0.0% | 0.05312 | 0.16031 | 0.87510 | 0.022314 | 299.3 | max |
| sparse | 26.5% | 0.05290 | 0.15967 | 0.87918 | 0.021980 | 330.9 | max |
| medium | 53.8% | 0.05263 | 0.15913 | 0.88454 | 0.021585 | 387.0 | max |
| three | — | 0.05309 | 0.16023 | 0.87436 | 0.022312 | 397.7 | max |
| coupled8 | — | 0.04778 | 0.14290 | 0.92084 | 0.016860 | 401.9 | max |

Development shortlist candidate — none. The filter requires passing the four original pointwise gates, central Mg response error no higher than three iterations, and lower measured cost than full coupling. No automatic promotion.

## Short NVE checks on the sparse model

* 1.0 fs × 40 steps. 8 individual changes of active status, 0.015764 meV/atom peak energy excursion and 2.039 Å closest contact.
* 0.5 fs × 80 steps. 8 individual changes of active status, 0.003953 meV/atom peak energy excursion and 2.039 Å closest contact.

[Methods](README.md) · [Folds](evidence/results.json) · [Timings](evidence/screen.json) · [Hindsight limits](evidence/oracle.json)
