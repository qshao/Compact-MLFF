# Which additional DFT labels merit a trial?

A finite force and energy dataset may underconstrain strain response, intermolecular energy differences and long-range electrostatics. Additional labels can help when the architecture connects those observables to the predicted energy. A separate output that leaves the force field unchanged can still look accurate. Check the target application independently.

See [grouped scientific campaigns](SCIENCE.md) for the optional stress, relative-energy and fixed-charge dipole fits and the [rc15 transfer screen](REPAIR.md) for an optional responsive charge correction. The research questions below still require matched benchmarks.

## Collect now

| System | Candidate | Collection and convention | First evaluation |
|---|---|---|---|
| Bulk periodic solids and liquids | Six independent stress components | Enable tstress in [Quantum ESPRESSO](https://www.quantum-espresso.org/Doc/INPUT_PW.html). Use a converged cutoff and k mesh. Save volume, sign, ordering and units. Check a diagonal component against a small symmetric strain on representative cells | Pressure bias, energy under strain, elastic response |
| Isolated molecules and clusters | Total dipole vector | Extract dip_moment from the converged [PySCF density matrix](https://pyscf.org/pyscf_api_docs/pyscf.scf.html). Convert to e Å and store origin. A charged system needs an explicit origin. Avoid treating periodic liquid cells as isolated dipoles | Dimer orientation curves and dipoles on unseen configurations |
| Molecular systems with anisotropic interactions | Quadrupole tensor | Use the same PySCF density. Record the origin, units and whether the tensor is traceless. Keep the convention fixed | Relative energy of rotated dimers, especially near zero net dipole |
| Same composition, charge, spin and method | Relative energies | Construct differences from already labeled geometries. These reweight existing information and do not add independent observations | Barrier heights, conformer order and interaction curves |

The first two auxiliary properties can be archived by the [portable importer](PORTABLE.md). The default study fits energies and forces. The [neural search](AUTO.md) can include periodic stress and use molecular dipoles for its fixed charge model. The rc15 transfer screen fits energies and forces. The PySCF JSON route takes atomic units, including positions, gradients and dipoles. Do not pass a default Debye vector as atomic units. The existing live GPUReference contract returns energy and forces. For stress, use the archived QE reader after checking convergence. Use archived results when available. If a property was never saved, a fresh calculation or access to the converged electronic state may be necessary.

## Test one change at a time

1. Freeze independent development groups, the architecture family, label budget, seeds and deployment caps. Maintain an untouched final confirmation set.
2. For periodic models, compare the baseline with a stress loss using the strain derivative of the same energy at fixed fractional coordinates, divided by volume. Normalize each loss by a declared error scale. Average the six components per cell. Keep strain and shear conventions consistent. Avoid counting stress and the equivalent virial twice. A [moment tensor potential study](https://arxiv.org/abs/2612.06655) illustrates joint energy, force and stress training for alloys.
3. For molecules, compare a model with an energy-coupled electrostatic term with and without dipole supervision. Enforce total charge exactly. Include the origin in the dipole calculation. [PhysNet](https://arxiv.org/abs/1902.08408) is a relevant example. Treat partitioned atomic charges as optional method-dependent diagnostics. A molecular dipole cannot uniquely determine all partial charges.
4. Compare a paired energy loss on linked training geometries. Keep all members of a scan in one split. Differences between unequal compositions require a consistent energy reference. For true binding energies, account for any new fragment calculations separately.
5. Retain a change only when it improves the declared observable without unacceptable regressions in energy, forces, stability or inference cost. Check liquid structure with adequate sampling. Report costs for extracting labels and training separately.

Defer full Hessians, polarizabilities and Born effective charges until the application warrants additional response calculations. Start with stress for periodic water and copper and total dipoles for water clusters.
