# Bring a development dataset and review a model

Install the CPU package and work from the extracted source tree on Linux. Use a new folder for each import and run. The example uses a synthetic Morse curve, even for the charged input. Never use its predictions as a physical potential.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python examples/portable.py demo-solid solid
compact-mlff portable import demo-solid/recipe.json demo-solid/data
compact-mlff portable inspect demo-solid/data
compact-mlff portable preflight demo-solid/data --engines configs/gpu_engines.example.yaml
compact-mlff study run demo-solid/data/study.yaml demo-solid/run
compact-mlff study verify demo-solid/run
compact-mlff portable promote demo-solid/registry demo-solid/run demo-solid/data demo-solid/policy.json
python -c 'from ase.io import read, write; write("query.extxyz",read("demo-solid/data/valid.extxyz").copy())'
compact-mlff portable predict demo-solid/registry query.extxyz
```

Repeat with demo-ion and ion for an isolated open-shell charged dimer. The solid recipe uses a mixed-element periodic cell. The application policies differ. Keep registries separate.

## Import contract

Copy the generated version 1 development recipe and substitute your sources, units, reference ID, settings, state and thresholds. Paths resolve beside the recipe. Use a single reference energy convention and one composition per study. Version the method when settings change. Provide an accuracy block as in the example. Optional cutoff is in Å. Optional budget replaces the example defaults with the [study budget](CONFIGURATION.md). The default is a small pair fit with two initial training structures and one acquisition round. Increase the budget before import for larger studies.

Give every source a path, format, units and role. Use pool or valid for stored labels, proposal for unlabeled structures. Assign group to an entire trajectory or use per-frame group_id metadata with genuine lineage. Reserve unrelated validation groups. Keep all final and confirmation data outside this workflow. Mark converged true only after checking all frames in a source, or provide per-frame booleans. This is a user attestation. Convergence cannot be inferred from an energy value.

| Format | Units | Input |
|---|---|---|
| extxyz | ase, atomic or ry-bohr | ASE-readable positions, energy and forces |
| traj | ase | ASE trajectory with saved results |
| espresso-out | ase | ASE parses completed QE results and converts native units, including stress when available |
| pyscf-json | atomic | JSON list of objects with symbols, positions in bohr, energy in hartree, gradient in hartree/bohr. Forces use the negative gradient. Optional dipole in e bohr |
| lammps-dump-text | ase | Metal units, explicit elements in type order, proposal only. Discard any labels |
| adapter | explicit | An installed trusted reader selected by adapter name |

The ASE convention is eV and Å. Atomic uses hartree and bohr. The ry-bohr option uses rydberg and bohr. The manifest lists the energy and length factors in that order. Forces scale as energy over length and stress as energy over volume. Use ASE tensile-positive stress, with no extra sign change after ASE QE conversion. For a single strain check supply strain_probe with axis (0, 1 or 2), positive fractional step, plus_eV and minus_eV for fixed fractional coordinates. Supply integer atom_ids and force_ids when independently known, or per-atom atom_id and force_id arrays. Without independent IDs a row permutation can escape detection.

Stored stress and molecular dipoles survive import. Charged dipoles require origin_A as a three-vector. The existing pair fit learns energy and forces. Auxiliary labels are available to custom trainers. Metadata inspection and study readiness are separate. Partial periodicity can be archived but the current study engine accepts only isolated or fully periodic systems. Duplicate screening uses pair distances and can conservatively flag distinct environments. Use modest datasets since the importer compares same-composition pairs in memory.

Inspect quarantine and action before running. Correct problems in a new source version and reimport into a fresh directory. Unreadable files and malformed recipes can stop the import. A ready import contains study.yaml. Keep output logs outside this directory because inspect verifies the entire inventory.

## Preflight

The offline plan includes initial calls and a relative cost estimate. External stages have separate actions for unavailable engines, elements and pseudopotentials, boundary conditions, charge, spin and resources. Set properties and gpu_MiB in the recipe for requested live properties and minimum free GPU memory. Existing GPU reference adapters expose energy and forces only. Package versions describe the running interpreter. Engine fingerprints identify configured executables and inputs. An available executable does not guarantee runtime compatibility.

Use the [workstation setup](GPU.md) for live work. Paths for GPU engines use COMPACT_MLFF_ROOT. Only passing --smoke ENGINE --gpu INDEX --output LOG_DIR to preflight requests a physical calculation on the first available geometry. Check calls and actions. Standard study submission and resume retain their existing device leases and label receipts. Smoke is a separate one-shot operation.

## Review and rollback

Only a verified matching stored development study with a winner can enter a registry. Keep the method, validation bytes, settings and policy fixed when adding training records. Promote the next qualifying run to the same registry. The previous model is rescored on the same development frames. Every metric must satisfy its limit and may regress by at most its optional regression allowance, zero by default. Inspect accepted and failed. Exceptions leave the active selection unchanged. Use the following after at least two accepted versions.

```bash
compact-mlff portable rollback demo-solid/registry
```

The registry keeps immutable bundle copies, training IDs, data manifest, input hashes and a deployment record. Retain raw inputs and study folders separately. A locked pointer selects a version. Hashes detect accidental changes. Trust the local operator, installed plugins and model files. Candidates remain development models and require independent confirmation.

| Check | Meaning of limit |
|---|---|
| force_rmse (required) | Cartesian component RMSE in eV/Å across all validation frames |
| energy_rmse | RMSE of energy per atom in eV |
| dimer or strain | Maximum relative energy error in eV against the first frame of an isolated two-atom or homogeneous strain curve |
| contact | Peak atomic force norm in eV/Å after shortening pair [i,j] to distance_A. Attractive or flat contacts abort review |
| drift | Peak absolute total energy change per atom in eV during NVE |
| rdf | Maximum total radial distribution error in units of supplied per-bin uncertainty |

Use zero-based indices for optional subsets. For dynamics provide ensemble NVE, temperature_K for initialization, dt_fs, steps and seed. RDF also requires edges_A, reference and uncertainty arrays. Use independent equilibrated reference statistics and adequate sampling. Short fixtures only check code paths. The RDF check averages sampled instantaneous histograms over the requested steps.

The deployment record uses descriptors of actual training atoms partitioned by element. Prediction reports system size, neighbor count and nearest distance per atom. Unknown chemistry, unseen sizes and distances above the policy radius trigger abstention. Choose the radius on development data. Distances are heuristic. Requesting --require-interval abstains because this registry has no validated prediction intervals. Direct open_model bypasses this additional screen.

## Contribute an adapter

Install only trusted code. The [fixture package](../../examples/adapters/portable_fixtures.py) demonstrates each callable. Discovery reads installed metadata. Execution runs ordinary Python with user privileges.

```bash
python -m pip install ./examples/adapters
compact-mlff portable adapters
echo '{"kind":"trainer","adapter":"fixture","checks":{"force_rmse":{"limit":0.1},"net":{"kind":"adapter","adapter":"fixture","limit":1e-7}}}' > adapter.json
compact-mlff portable evaluate demo-solid/data adapter.json
```

Register the corresponding compact_mlff.adapters.v1 entry-point suffix from the example pyproject. A reader takes (path, options) and yields ASE structures. A calculator factory takes (options). A trainer takes (pool, options). Both return ASE calculators with energy in eV and forces in eV/Å. A check takes (validation_cases, calculator, options) and returns a finite nonnegative scalar error. Use CPU adapters here. The evaluation path reports development metrics and does not serialize arbitrary plugin models. Tests exercise translation invariance, net force, invalid roles and missing adapters. Existing ranking plugins use a separate API.
