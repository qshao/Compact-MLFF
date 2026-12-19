# Two complete studies with classical labels

Run these commands from the repository root after [installation](../../README.md#first-study). Both examples generate structures and labels locally using ASE. No proprietary data, frozen evaluation records, pretrained potential or DFT program is required.

```bash
python examples/materials.py water runs/water
compact-mlff study verify runs/water/fit
compact-mlff study verify runs/water/replay
python examples/materials.py copper runs/copper
compact-mlff study verify runs/copper/fit
compact-mlff study verify runs/copper/replay
```

## What the data represent

| Dataset | Geometry | Labels | Interpretation |
|---|---|---|---|
| water | Two rigid water molecules with random orientations and oxygen separations from 2.85 to 3.65 Å | ASE TIP3P intermolecular energy and forces | Tests orientational variation. Intramolecular stretching, bulk liquid and bond breaking are outside this example |
| copper | 32-atom periodic FCC cell with isotropic lattice strain within ±2% and independent Cartesian displacements of standard deviation 0.035 Å | ASE effective medium theory (EMT) | Tests small crystal distortions. Defects, phase transitions and diffusion are outside this example |

The [generator](../../examples/materials.py) draws 12 pool frames and four validation frames with different random seeds and group IDs. It stores all 16 labels before the study starts. The budget counts labels consumed during a replay. It does not measure savings from calculating them live.

## Read the result

1. Inspect `runs/water/inputs/study.yaml`. Four training anchors and four validation frames consume the initial eight calls. Two batches of two can bring the total to twelve.
2. Open `runs/water/fit/report.html`. Compare the two radial pair widths across training sizes. The example limits are 5 meV/atom energy RMSE, 100 meV/Å force RMSE and 500 meV/Å largest component. These are illustrative.
3. Inspect `runs/water/replay/benchmark.json`. Each arm uses the same width-eight estimator. The three seeds vary the initial draw. The summary uses mean force RMSE and sample standard deviation across seeds. The replay is distinct from model selection in the fit.
4. Repeat with copper. Compare methods within a dataset. Different chemistries and energy conventions make raw cross-dataset rankings difficult to interpret.

Both examples returned DEVELOPMENT_MATCH in local Python 3.11 testing with ASE 3.29.0. The four validation frames serve development decisions. Neither example includes independent application qualification. For a new experiment change the policy and use a fresh output directory. To examine another label source follow [the stored-data guide](TUTORIAL.md#4-substitute-your-own-data).
