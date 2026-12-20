# Can learned dispersion compensate for a narrower water network?

This is a development study of the [periodic latent model](../../docs/v1/LATENT_WATER.md). The starting checkpoint architecture has been simplified to isolate the effect of dispersion. [Measured results](TRAINING_RESULTS.md) and [per-fit records](evidence/training/outcomes.json) include failures.

## Design

All fits share a 4 Å neural cutoff, 16 Gaussian radial channels per species, invariant angular features and a neutral latent electrostatic head. The extra Born–Mayer head is disabled throughout. This keeps the width and dispersion comparisons interpretable. The following models each run twice, with seeds 37123 and 37124.

* **Wide** uses two hidden layers of width 32 and no dispersion head.
* **Slim** changes width to 16.
* **Joint** adds one positive dispersion channel to Slim. The periodic dispersion term uses a damped inverse sixth power. The total energy and forces alone determine its parameters.
* **Guided** has the same architecture as Joint. It also fits the dispersion component to the existing finite-range revPBE0 D3(0) evaluator. These auxiliary labels depend on geometry. They approximate a choice of decomposition and do not supply independent quantum data. D3 includes additional terms and uses different damping. It is never added a second time to the total reference.

The first 48 canonical training and first 12 validation frames are CP2K revPBE0-D3 periodic water boxes with 192 atoms. The study reuses the original training gauge and corrects the residual mean energy using only its 48 training examples. Every fit gets the same 24 passes through the data and the same shuffled order within each seed. All training uses FP64. Adam starts at 0.004 with gradient norm clipping at 10. The rate falls to 0.0012 for epochs 16–21 and 0.00024 for 22–24. The total loss is force component MSE plus 16 times per-atom energy MSE, using eV and Å. Guided adds 100 times the per-atom dispersion energy MSE and 20 times the dispersion force component MSE. There is no early stopping or validation offset. The final holdout was not opened.

## Faster force training

For a fixed training geometry, the PME energy for one field is half the quadratic form of its per-atom weights with a matrix K. We build K using the same torch-pme filter and interpolation, applying the operator to blocks of unit sources. For each row we also store the derivative of that atom's interpolation with respect to its own position. The two equal slots of the symmetric quadratic form cancel the factor of one half for this explicit derivative. Autograd handles the implicit derivative through the weights and shared encoder.

This representation is exact to first order at the stored geometry. It preserves derivatives of a force loss with respect to model parameters. It cannot provide Hessians, cell derivatives, forces on a displaced frame or MD. Storage scales quadratically with atom count. The two FP64 responses for these 192-atom frames require about 2.25 MiB per frame. The trajectory driver always uses the original or accelerated PME on the current coordinates.

The response builder compares energies, forces and gradients of a combined energy and force loss with direct torch-pme on the first train and validation geometries. A mismatch of 1e-8 or more aborts preparation. The study checks each reloaded fit against direct PME across all validation frames. It also checks one force component with centered finite differences at 1e-4 and 1e-5 Å. The final absolute tolerance is 2e-6 eV/Å. The MD callback compares against freshly generated reference edges every 500 steps and at initialization.

## Dynamics and exclusions

The energy and force analysis includes all 12 validation frames. The fixed-water MD test requires unambiguous O–H assignments. The eligibility screen accepted 28/48 training and 4/12 validation frames. This is a restriction on the MD test only. The excluded geometries are not thereby invalid DFT labels. See the [training screen](evidence/training/train_screen.json) and [validation screen](evidence/training/valid_screen.json).

The original starting frame was ch_water:1293. The proposed lower-force frame ch_water:0308 failed the eligibility check before integration. The replacement ch_water:1237 had the smallest force RMS among eligible validation frames, 1.830 versus 1.884 eV/Å for the first frame. The two starts do not give a strong high-versus-low force contrast. All models use both starts and identical initial velocity seed 37123. Single-rank LAMMPS NVE uses a 0.5 Å neighbor skin, 0.25 fs steps and up to 2,000 steps (0.5 ps). The initial velocities target 300 K. There is no thermostat or equilibration. The original O–H distances are checked every step against 0.5–1.6 Å. Ambiguity and changed assignments are checked every 500 steps. Any failure ends that trajectory. A completed run cannot certify equilibrium properties or long-duration stability.

## Reproduction on this workstation

First follow [the build and environment setup](README.md). Run from the research directory. Each service must complete before the dependent command. Fresh experiments should use fresh run directories. The CPU smoke commands do not use a GPU.

```bash
"$P" prepare.py cpu_pre --cpu
"$P" train_study.py cpu_pre smoke_fit --cpu
"$P" -m pytest -q test_engine.py test_decomposition.py "$ROOT/tests/test_latent.py"
"$P" screen.py
bash launch.sh responses prepare.py responses
bash launch.sh learn train_study.py responses fits
"$P" component_audit.py
WATER_GPU=1 bash launch.sh matched1 trajectory_study.py fits matched
"$P" study_report.py
```

The launcher defaults to GPU 0. The trajectory study can use GPU 1 as shown. All runs acquire the device lease. The study stores hashed responses per frame, an optimizer checkpoint after epoch 1 and every fourth epoch, and separate trajectory receipts per model and start. Restart with identical arguments and a new service name. The trajectory runner restarts any incomplete trajectory from its specified initial condition. Numerical results require the original labels and build. The preserved outcome file alone suffices to regenerate the tables with the tables function in study_report.py.
