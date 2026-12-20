# Precision results on CPU

Differences use the same weights in FP64 as the reference. Speed is the median time ratio for five-call blocks. Stress and force maxima cover all components. Δ drift is the largest absolute deviation in energy change per atom across 17 NVE steps.

| Model | Precision | ms/call | Speed | Max ΔE (meV/atom) | Force RMS Δ (eV/Å) | Max ΔF (eV/Å) | Max Δstress (eV/Å³) | Δ drift (meV/atom) | O–H retained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| local | fp64 | 13.63 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| local | neural32 | 12.74 | 1.070× | 3.08e-05 | 8.38e-07 | 5.09e-06 | 8.93e-09 | 1.99e-05 | True |
| local | mesh32 | 13.74 | 0.992× | 0 | 0 | 0 | 0 | 0 | True |
| local | fp32 | 12.19 | 1.118× | 0.000169 | 1.63e-05 | 0.000179 | 8.52e-08 | 0.000181 | True |
| charge | fp64 | 41.98 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| charge | neural32 | 45.62 | 0.920× | 3.22e-05 | 8.74e-07 | 5.48e-06 | 9.19e-09 | 2.21e-05 | True |
| charge | mesh32 | 44.12 | 0.951× | 6.08e-06 | 1.21e-07 | 1.13e-06 | 8.02e-10 | 9.26e-06 | True |
| charge | fp32 | 46.61 | 0.901× | 0.000172 | 1.63e-05 | 0.000178 | 1.09e-07 | 0.000292 | True |
| dispersion | fp64 | 72.07 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| dispersion | neural32 | 72.14 | 0.999× | 3.88e-05 | 8.67e-07 | 4.99e-06 | 7.11e-09 | 2.88e-05 | True |
| dispersion | mesh32 | 64.55 | 1.116× | 1.99e-06 | 1.25e-08 | 5.31e-08 | 2.22e-10 | 8.01e-07 | True |
| dispersion | fp32 | 68.01 | 1.060× | 0.000182 | 1.64e-05 | 0.000181 | 1.24e-07 | 0.00019 | True |
| both | fp64 | 114.94 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| both | neural32 | 117.20 | 0.981× | 3.49e-05 | 8.6e-07 | 5.24e-06 | 9.14e-09 | 3.52e-05 | True |
| both | mesh32 | 101.04 | 1.138× | 3.6e-06 | 1.2e-07 | 1.27e-06 | 9.39e-10 | 1.88e-05 | True |
| both | fp32 | 102.50 | 1.121× | 0.000173 | 1.63e-05 | 0.000177 | 1.31e-07 | 0.000262 | True |
| full | fp64 | 115.73 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| full | neural32 | 118.02 | 0.981× | 4.22e-05 | 7.11e-07 | 4.97e-06 | 1.52e-08 | 1.95e-05 | True |
| full | mesh32 | 100.84 | 1.148× | 3.69e-06 | 6.34e-08 | 4.31e-07 | 2.48e-10 | 5.6e-06 | True |
| full | fp32 | 102.48 | 1.129× | 0.000165 | 1.48e-05 | 0.000161 | 9.41e-08 | 0.000203 | True |
