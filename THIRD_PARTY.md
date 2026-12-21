# Third-party review for 1.0.0rc15

The MIT license in LICENSE covers the project's own code. The release contains Python, C++ and CUDA sources and a local settings editor. The project wheel does not bundle dependency wheels, engine binaries, containers, pseudopotentials, GPU libraries, datasets or pretrained parameters.

## Installed separately

The Linux Python 3.11 [wheel inventory](docs/v1/requirements-linux-py311.txt) records exact file hashes, including build, transitive and test dependencies. Based on their wheel metadata and notices, the direct dependencies are NumPy and SciPy (BSD family with separate bundled library notices), ASE (LGPL-2.1-or-later) and PyYAML (MIT). Setuptools, build, wheel and pytest report MIT. The inventory also includes Matplotlib and its dependencies. Preserve each upstream distribution's notices when preparing any separate environment. No environment redistribution is assessed here.

## Optional integrations outside the portable CPU suite

| Component | Evidence or concern | Release treatment |
|---|---|---|
| MACE v0.3.17, GPUMD 5.9.1 | MIT and LGPL-3.0-or-later respectively, additional component notices can apply | External research installations only |
| LES fadfb0ca3b89ed371e5de6b383f4425defabd4a8 | No clear grant identified in the inspected checkout | No code or weights shipped. Resolve permissions before any redistribution |
| torch-pme 0.6.0 and s-dftd3 1.7.0 | BSD-3-Clause and LGPL-3.0-or-later respectively | Optional, installed separately for the latent water study |
| GPU4PySCF/PySCF, Quantum ESPRESSO, xTB, LAMMPS | Separate programs with version-specific builds, libraries and parameter files | Project adapters and an example profile supplied |
| CUDA, HPC SDK, containers, Torch, OpenMM, Calorine | Separate runtime terms and hardware constraints | Outside the base installation |
| External water data, trajectories, labels, checkpoints | Source and model rights vary by artifact | Excluded, examples generate synthetic inputs locally |

This inventory covers the specified artifacts. Recheck any new upstream version or proposed data bundle separately.

## CURATOR attribution

Per-element vector errors and ensemble force variance follow the evaluation methods of [CURATOR](https://github.com/Yangxinsix/curator/tree/ed2f884e84327a5761580a1a99dc29b6486ff7d2). These adaptations use the project's NumPy and ASE interfaces. The upstream notice follows.

```
MIT License

Copyright (c) 2024 Technical University of Denmark

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The optional inference library builds locally using CMake, OpenMP and OpenSSL libcrypto. The CUDA option also needs the NVIDIA toolkit and Thrust. The LAMMPS pair plugin and callback use a separately installed LAMMPS library. The plugin also requires matching MPI libraries. Review the terms of linked components before distributing a compiled runtime or executable. The portable archives contain the source files only.

NVIDIA cuPotential and the nv-openmm-plugin wheel are separately licensed optional dependencies. Review [the component licenses](https://github.com/NVIDIA/cuPotential/blob/main/LICENSE) before use or redistribution. No NVIDIA plugin or runtime binaries are included in the portable release.

## Salt research files

The source repository includes project-generated geometries, numeric DFT results, fitted compact coefficients and performance records. The optional MACE-MPA-0 reference, LAMMPS installation, Quantum ESPRESSO executable, NVIDIA software and pseudopotential files must be obtained separately under their respective terms. See the [study guide](docs/v1/IONIC.md).
