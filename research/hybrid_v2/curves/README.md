# Reproduce the training-size study

The [protocol](../CURVE_PROTOCOL.md) defines the comparison. All inputs are training or previously inspected development data. The [training archive](train256.tar.gz) contains the two training manifests and eight nested extxyz files. The source of each original label is documented in the [expansion record](../TRAIN256.md). Raw QE scratch stays in local run storage.

From a fresh repository root, activate the framework environment with ASE, SciPy, PyTorch, torch-pme 0.6.0, Matplotlib and pytest. Use the following commands. Skip extraction if the local verified datasets already exist. The CPU preparation stage uses 12 processes and the development scorer uses six. There are no new MD or DFT jobs.

```bash
export PYTHONPATH="$PWD/src:$PWD/research:$PWD/research/molten_salt:$PWD/runs/latent/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
tar -xzkf research/hybrid_v2/curves/train256.tar.gz
python -m pytest -q research/hybrid_v2
python -m hybrid_v2.curve_data
python -m hybrid_v2.curve_fit nacl
python -m hybrid_v2.curve_fit mgcl2
python -m hybrid_v2.curve_eval
python -m hybrid_v2.curve_report
python -m hybrid_v2.curve_check
```

The generated results land under `runs/hybrid_v2/curves`. Use a clean output directory to repeat an experiment with different code or settings. The fitting step uses the original core, force and energy weights and six normalized ridge penalties. Up to four folds balance whole melts by frame count. Energy offsets and column scales are learned within folds. The mean of the fold losses selects ridge per architecture and one model per subset. The recorded grouped RMSE pools out-of-fold predictions after tuning. It is a training diagnostic, not an independent test.

The [CSV](curves.csv) has one row per fitted variant. The selected column flags the grouped training choice for each subset. The 42 [NaCl fits](nacl-freeze.json) and 60 [MgCl₂ fits](mgcl2-freeze.json) preserve coefficients, offsets, training indices and fold assignments. The [metrics](metrics.json) come from direct energy differentiation and include frame-level and species errors. All force quantities use eV/Å. RMSE uses Cartesian components, while P75, P95 and maxima use per-atom vector norms. Energy is in meV/atom. Na stress maximum is the worst vector error over three compressed structures. Mg response is the RMS error of the central force change over two pairs.

The static flag requires energy RMSE ≤5, component RMSE ≤0.10, vector P95 ≤0.35 and vector maximum ≤0.8 on the routine development set. It excludes the stress, paired response, speed and MD gates. A passing row alone does not qualify a model for simulation.
