# Precision results on NVIDIA RTX A6000

Differences use the same weights in FP64 as the reference. Speed is the median time ratio for five-call blocks. Stress and force maxima cover all components. Δ drift is the largest absolute deviation in energy change per atom across 17 NVE steps.

| Model | Precision | ms/call | Speed | Max ΔE (meV/atom) | Force RMS Δ (eV/Å) | Max ΔF (eV/Å) | Max Δstress (eV/Å³) | Δ drift (meV/atom) | O–H retained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| local | fp64 | 8.47 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| local | neural32 | 8.64 | 0.980× | 5.69e-05 | 9.14e-07 | 4.32e-06 | 1.34e-08 | 1.88e-05 | True |
| local | mesh32 | 8.40 | 1.008× | 1.85e-14 | 3.28e-16 | 3.55e-15 | 5.9e-17 | 0 | True |
| local | fp32 | 8.56 | 0.990× | 0.000199 | 1.64e-05 | 0.000179 | 1.05e-07 | 0.000178 | True |
| charge | fp64 | 37.24 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| charge | neural32 | 37.70 | 0.988× | 4.73e-05 | 9.29e-07 | 5.35e-06 | 1.49e-08 | 2.28e-05 | True |
| charge | mesh32 | 37.74 | 0.987× | 6.08e-06 | 1.24e-07 | 1.52e-06 | 7.32e-10 | 1.05e-05 | True |
| charge | fp32 | 37.50 | 0.993× | 0.000192 | 1.63e-05 | 0.000176 | 1.19e-07 | 0.00026 | True |
| dispersion | fp64 | 36.39 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| dispersion | neural32 | 36.84 | 0.988× | 5.65e-05 | 9.23e-07 | 4.95e-06 | 1.16e-08 | 2.39e-05 | True |
| dispersion | mesh32 | 36.73 | 0.991× | 2.47e-06 | 1.27e-08 | 6.48e-08 | 1.74e-10 | 1.17e-06 | True |
| dispersion | fp32 | 36.51 | 0.997× | 0.000211 | 1.64e-05 | 0.000179 | 1.1e-07 | 0.000171 | True |
| both | fp64 | 62.02 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| both | neural32 | 62.42 | 0.994× | 4.48e-05 | 9.16e-07 | 4.81e-06 | 1.4e-08 | 2.66e-05 | True |
| both | mesh32 | 62.73 | 0.989× | 7.43e-06 | 1.18e-07 | 1.2e-06 | 8.69e-10 | 1.3e-05 | True |
| both | fp32 | 63.11 | 0.983× | 0.000193 | 1.63e-05 | 0.000176 | 1.26e-07 | 0.000245 | True |
| full | fp64 | 65.29 | 1.000× | 0 | 0 | 0 | 0 | 0 | True |
| full | neural32 | 65.43 | 0.998× | 5.81e-05 | 7.25e-07 | 5.05e-06 | 8.72e-09 | 3.07e-05 | True |
| full | mesh32 | 65.42 | 0.998× | 3.69e-06 | 6.32e-08 | 4.84e-07 | 3.43e-10 | 4.54e-06 | True |
| full | fp32 | 65.20 | 1.001× | 0.000202 | 1.49e-05 | 0.00016 | 8.75e-08 | 0.000225 | True |
