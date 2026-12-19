# Grouped scientific campaigns

Use this command to test compact conservative models on stored development data. It runs on a CPU. The new grid is separate from native GPU training, the seven-policy uncertainty replay and live reference acquisition.

## Run a synthetic check

From the extracted source root with the package installed, use a new working directory for each campaign.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python examples/portable.py runs/solid solid
compact-mlff portable import runs/solid/recipe.json runs/solid/data
compact-mlff study science runs/solid/data/study.yaml runs/review
compact-mlff study status runs/review
compact-mlff study verify runs/review
```

Read science.json first. DEVELOPMENT_MATCH permits inspection of the development model with study predict or compact_mlff.api.open_model. NO_MATCH withholds the model directory. The frozen fit in the audit trail is diagnostic. Neither decision certifies an application. Use the ordinary study confirm workflow only after locking the study and obtaining a fresh independent sample with matching method, system names and units. Keep the sample separate from all development stages.

## Use bulk water

Prepare a [stored development study](PORTABLE.md) with a fixed composition, one method, at least four pool trajectory groups and separate validation groups. The archived demonstration used neutral periodic H128O64 in a cubic cell. The [water policy](../../configs/science_water64.json) configures the diagnostic runs. It does not supply geometries. Adjust the study paths to your own input.

```bash
compact-mlff study science water/study.yaml water-review --policy configs/science_water64.json
compact-mlff study verify water-review
```

The command checks intact neutral water topology when water mode is enabled. It accepts other water box sizes. The demonstration used 64 molecules per frame. For the archived study, the cutoff was 5.5 Å, support radius 0.15 and stored call budget 14. The two system names represented different trajectories at the same state. Labels came from Quantum ESPRESSO PBE, PAW, Γ point and 75/600 Ry cutoffs. Private development inputs are outside the distribution.

An interrupted run can resume with the same command plus --resume. Completed stages use atomic JSON receipts. Changes to the protocol, source fingerprint or original data require a new run. An interrupted MD stage restarts that short trajectory with the original seed. Avoid using this diagnostic runner for production sampling.

## Protocol and evidence

| Stage | Procedure and files |
|---|---|
| P20 · Supervision | protocol.json fixes the grid. Compare radial widths 8 and 12, a quadratic neighbor-density basis and regularization and relative-energy variants. Each frame uses per-atom energy and component-normalized forces. The relative variant adds centered per-atom energy rows with multiplier 5. These reuse existing observations. |
| P21 · Statistics | nested.json records leave-one-trajectory-out evaluation. Each outer training partition chooses a variant by inner grouped validation. The paired contrast uses the same outer groups and an eight-function radial baseline. Resample group differences 2,000 times. Report an exploratory percentile interval. With fewer than eight groups or a difference within the practical margin, withhold directional conclusions. Overlapping fits induce dependence. |
| P22 · Physics | physics.json reports transformations, net force, directional energy derivatives on every validation geometry and smooth cutoff checks. Periodic tests include cell replication, wrapping and six stress derivatives. Isolated tests include torque. A numerical pass does not establish accurate pressure or dissociation. |
| P23 · Data quality | quality.json measures support against other groups, flags net force inconsistencies and compares refits with each trajectory removed on matching remaining probes. Positive removal deltas indicate higher force error after removal. These diagnostics never silently discard labels. |
| P24 · Cost | learning.json varies the number of training trajectories and seed order with one evaluation group excluded. Results depend on the selected architecture. Report observed gains per relative cost unit. A bounded power-law forecast requires at least five group counts and a stable fit. It is exploratory. |
| P25 · Diagnosis | diagnosis.json links measured model differences, group removal, coverage and cross-validation failures to suggested controlled experiments. Review hypotheses before commissioning new calculations. |
| P26 · Transfer and exploration | validation.json contains refits that exclude the tested system and shared parent groups where there are enough other groups. exploration.json records screened proposals ranked by model disagreement. Water perturbations preserve molecule geometry. proposals.extxyz, when present, contains no inherited labels. |
| P27 · Application | application.json reports optional [named checks](PORTABLE.md#review-and-rollback). md-*.json starts one NVE pilot per validation group with a zero-momentum velocity draw at the requested initial temperature. Check the entire trace, excursion and failure reason. Water diagnostics include fixed input density, total pressure including kinetic stress, pair RDFs, oxygen displacement and donated hydrogen bonds using O–O ≤ 3.5 Å and H–O···O ≤ 30 degrees. |
| P28 · Controller | optimization.json records the selected model and candidate scores at each batch. The controller prioritizes local novelty near larger cross-fitted residuals. It selects the smallest passing coefficient count, breaking ties by worst threshold ratio. If none passes it retains the lowest-ratio diagnostic fit. frozen.json is written before external development scoring. Saved model bundles can enter the portable registry with matching data and policy. |

### Training and limits

The configuration supplies the study geometry, stored method, seed-independent limits, cutoff, radius and budget. The command uses its own candidates and seeds. It never runs the models listed in the ordinary study grid. Keep search, fidelity, generation, sampling and scorer plugin policies in their respective commands. The cost ceiling and call limit include validation. The first seed determines a group-balanced candidate pool. Initial coverage uses at least one example from each pool group and the configured calibration count across systems. The batch and round limits cap expansion. When stop_when_met is true the controller may end after a passing pool comparison. Inner and outer error estimates are conditional on the selected dataset. Independent validation is still necessary. Stored files are parsed for integrity in full. Debits count the labels used by the campaign.

Complete periodic stress labels enable extra fits using the six ASE tensile-positive components multiplied by volume per atom and divided by √6. Molecular dipoles in e Å enable a separate constrained least-squares estimate of one fixed charge per element using training frames only. The isolated point-charge interaction contributes to both total energy and forces, with the short-range head fitted to residuals. This is a small fixed-charge baseline with no polarization or periodic electrostatics. Supply dipole_origin_A for charged inputs. Missing auxiliary labels disable the corresponding comparison. Partial or incompatible auxiliary data stop the run. Selection uses energy and force limits. The new basis is independent of MACE-LES and NEP.

The JSON policy accepts seeds, margin in meV/Å, attempts, water, steps, stride, temperature_K, dt_fs, max_drift_meV_atom and checks. The drift gate uses maximum absolute total-energy excursion per atom. The stability guard stops for a broken water bond envelope, overheating or large forces. Optional checks require a force_rmse entry. Without a declared reference RDF check, water observables remain descriptive. A fixed cell sets the density. Short traces cannot determine equilibrium pressure, diffusion or converged liquid structure. The controller withholds export for failed grouped or validation limits, suspect reference net forces, failed physical checks, MD instability or failed application gates.

The Python equivalents are compact_mlff.api.campaign(config, output, **policy) and compact_mlff.api.verify_campaign(output). Use pathlib paths. Verification checks inventory hashes, stage receipts, selection history, group membership, metrics and the bundle. Hashes protect against unintended changes in a trusted workspace.

[Read the 64-molecule bulk-water development results](WATER64.md).
