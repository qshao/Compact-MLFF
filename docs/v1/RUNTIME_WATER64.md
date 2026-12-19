# Native runtime evidence on periodic 64-water bulk liquid

For the current release see [rc15 results and limitations](RC15.md). The measurements below describe earlier experiments.

The rc8 replay passed the numerical development checks. It used the already frozen [rc7 distilled model](AUTO_WATER64.md) and stored Quantum ESPRESSO PBE development data. The original split contained seven training, three tuning and four validation geometries. No independent final data, additional DFT or model refit entered this runtime comparison.

## Same-model timing

The test used physical GPU 1, an RTX A6000, driver 620.70.06, CUDA toolkit 12.1, GCC 11.4, Python 3.11.15, PyTorch 2.5.1+cu124 and ASE 3.29.0. ASE Velocity Verlet ran on the host at 0.25 fs. Timings used one 192-atom tuning frame, changed coordinates, three warmup calls and synchronous force return to the host. Each of three shuffled blocks had 20 timed calls and 20 MD steps per backend. Values are medians across blocks. Other CPU tests were running during part of the release replay.

| Implementation | P95 force call in ms | MD steps/s |
|---|---:|---:|
| PyTorch CPU | 18.70 | 47.15 |
| PyTorch CUDA | 13.99 | 53.55 |
| C++ CPU double, one thread | 7.98 | 160.93 |
| C++ CPU double, four threads | 4.46 | 361.41 |
| C++ CPU double, eight threads | 3.35 | 391.70 |
| Native CUDA double | 2.71 | 464.57 |
| Native CUDA mixed | 2.54 | 474.44 |

The selected native CUDA mode achieved 8.86 times the PyTorch CUDA MD rate in this small benchmark. The ranges for double and mixed overlap. An earlier radial and angular build with five blocks of 40 steps measured 512.83 and 513.02 steps/s respectively, against 54.25 steps/s in PyTorch CUDA. The initial GPU 1 stage profile measured 71.80 ms per forced Python neighbor rebuild and 8.09 ms for the neural energy and derivatives. Rebuilds are intermittent. Native timing includes host-side neighbor work and the transfers. No general speed multiplier follows from one system.

## Numerical gates

Double precision on one water frame matched PyTorch forces to within 1.6e-14 eV/Å for radial, angular and message models on both CPU and CUDA. The selected mixed mode on four validation frames differed from PyTorch by at most 5.40e-10 eV/atom, 7.91e-10 eV/Å and 4.08e-12 eV/Å³. Weight-only INT8 simulation failed the energy tolerance in the first comparison, with a maximum error of 6.69e-5 eV/atom against 1e-5. This mode was excluded.

The earlier build completed two 2,000-step NVE checks, each spanning 0.5 ps. Maximum total energy excursions were 0.0685 and 0.0459 meV/atom. The release replay used two 100-step checks, with excursions of 0.0685 and 0.0403 meV/atom. The native mixed model's energy RMSE against stored DFT was 1.21 and 2.97 meV/atom. Force component RMSE was 207.39 and 205.40 meV/Å. Compilation preserved the existing model's accuracy limitations.

A separate single-rank LAMMPS 22 Jul 2025 Update 4 callback test ran 100 steps with the earlier build, in CPU and CUDA modes. Initial force components matched the native ASE calculation within 1.4e-14 eV/Å and configurational pressure within 3e-11 bar. This checks the sign, units and ordering of the virial on that frame. No cross-engine speed ratio is inferred.

## Separate architecture search

A development run used six eligible radial and angular models before the message adapter was added. It ran three training budgets and three seeds with native timings. The fastest recommendation was the compressed FP32 bundle. Its original PyTorch evaluation failed the directional derivatives and net-force gate. Net forces ranged from 3.16e-6 to 5.16e-6 eV/Å against a 1e-6 limit. The decision was NO_MATCH and the workflow withheld export. This differs from the frozen-model runtime test, which keeps geometric operations and accumulation in double. The released [search policy](../../configs/runtime_water64.json) can now include message models, so results may differ.

These short tests cannot establish liquid structure, transport, experimental accuracy, or suitability for production. See [installation and scope](RUNTIME.md).
