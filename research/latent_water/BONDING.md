# Continuous O–H interactions in the latent water model

The angular variant gives the lowest force error among our compact models. The main evidence for the design comes from keeping the training budget fixed and adding 15 parameters to Joint. The comparison against archived models measures the remaining accuracy gap.

## Development results

Each frame contains 64 periodic waters. Compact results are means of two per-seed RMSEs on the same 12 validation frames after 24 epochs on 48 training frames. Seeds were 37123 and 37124. See [training protocol](TRAINING.md) and [previous controls](TRAINING_RESULTS.md). No final split was used.

| Model | Parameters | Energy RMSE (meV/atom) | Force component RMSE (eV/Å) |
|---|---:|---:|---:|
| Joint | 1,395 | 43.15 | 0.4335 |
| Wide | 3,266 | 38.21 | 0.3937 |
| Morse | 1,407 | 22.10 | 0.3260 |
| Bond order | 1,408 | 20.23 | 0.3224 |
| Angular | 1,410 | 20.77 | 0.3132 |
| Archived NEP | — | 8.18 | 0.1284 |
| Archived qNEP | — | 6.41 | 0.1163 |
| Archived MACE | 60,528 | 4.16 | 0.0533 |
| Archived MACE-LES | 54,944 | 2.70 | 0.0478 |

The four archived P6 runs used the 1,270-frame training split and different optimization budgets. We verified the archived predictions, frame IDs, energy convention and model hashes. Counts for MACE and MACE-LES sum PyTorch parameter elements in those particular checkpoints. Data efficiency, memory and throughput comparisons require matched learning curves and hardware measurements. A small network can still spend most of its time on neighbors, derivatives and reciprocal space.

## Design

[BondWater](bonding.py) augments the learned short-range energy, latent electrostatics and damped periodic dispersion. Every nearby O–H pair is eligible, with no permanent donor list in the energy. Forces differentiate the full sum, including environment dependence.

1. **Morse** uses endpoint species and smooth coordination to adjust a 4.5 eV well, inverse length 2.2 Å⁻¹ and reference distance 0.97 Å. The corrections are bounded by 25%, 25% and 0.08 Å respectively. Coordination fades from 1.05 to 1.55 Å. The explicit pair energy fades from 1.2 to 2.1 Å. A constant 9 eV per oxygen sets the energy reference.
2. **Bond order** weakens attraction as competing neighbors exceed the preferred coordination.
3. **Angular** adds an oxygen-centered bending energy with a learned preferred cosine initialized at 104.5° and learned stiffness. First and second moments of weighted unit vectors evaluate the sum over distinct H pairs in linear work per neighbor list. A test checks energy and gradients against explicit triplets.

The terms are inspectable. Their partition is underdetermined by total energies and forces. The learned well depth alone cannot establish the physical dissociation energy.

## Synthetic checks

![Two-seed energy curves for stretch and displacement](evidence/bonding/scans.png)

The periodic 12.5 Å cell contains one water for stretching and two for the imposed displacement at 2.8 Å O–O separation. Other atoms stay fixed. The angular model predicts a rise of 3.93–4.05 eV at 4.5 Å relative to 0.97 Å. Changing the interaction form shifts the two-water endpoint from about 1.56 to 2.38 eV. These unlabelled geometries test numerical behavior. Reversing evaluation order checks reproducibility. Neither test validates a reaction path, charge state, bond energy or barrier. The graph requires neutral stoichiometric H/O systems.

The largest sampled scan force discrepancy against centered energy differences was 1.22 × 10⁻⁸ eV/Å. Across six fits the direct and accelerated single-frame energies and forces agreed within 3 × 10⁻¹⁴ in eV and eV/Å respectively.

## Dynamics and limits

Each seed ran two LAMMPS NVE starts with 300 K velocity initialization, 0.25 fs steps and a target of 0.5 ps. The monitoring code tracks original O–H distances and periodically checks molecular assignment without restraining the forces. Morse and bond order each finished three of four runs. Ambiguous assignment stopped Morse at step 1,000 and bond order at step 1,500. Angular finished four of four but reached 717 K at a sampled point and ended at 545–574 K. Heating in NVE can reflect potential energy relaxation. Completion gives insufficient evidence for equilibrium or reactive simulations.

Next compare with equal training sets, force budgets and hardware. Measure wall time at matched accuracy. Independently label stretched, dissociated and proton-sharing structures with appropriate electronic states before evaluating chemistry.

## Reproduction on this workstation

Follow [setup](README.md) and build the [response cache](TRAINING.md). Run each service after its predecessor succeeds. Use distinct service names for retries. The report requires the local P6 archives, trusted checkpoints and Matplotlib. Run from this directory with the documented Python environment.

```bash
WATER_GPU=1 bash launch.sh bondfit bond_fit.py bonds
WATER_GPU=1 bash launch.sh bondeval bond_eval.py bonds bondmd
"$P" bond_report.py
"$P" -m pytest -q test_engine.py test_decomposition.py test_bonding.py ../../tests/test_latent.py
```

The [protocol](evidence/bonding/protocol.json), [per-fit and trajectory results](evidence/bonding/outcomes.json) and [archived comparison](evidence/bonding/archives.json) are available without the local GPU runs.
