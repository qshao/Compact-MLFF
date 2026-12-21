# Reproduce the MgCl₂ refinement study

Use the [Hybrid V2 environment](../README.md), the [fixed expert archive](../experts/README.md), routing protocol and original training caches. The evidence directory supplies fitted parameters and numerical results. Rebuilding the design also needs the workstation's local training archives.

## ASE inference

From the repository root with the Python paths from the Hybrid V2 setup, use a periodic neutral MgCl₂ ASE Atoms object. No reference calculator or labels are required.

```python
from hybrid_v2.switched.model import SwitchedHybrid

atoms.calc = SwitchedHybrid(
    "research/hybrid_v2/switched/evidence/ordered/model-adaptive.json"
)
forces = atoms.get_forces()
print(atoms.calc.gate)
```

The model files directly under evidence are the first sign-only fits. The ordered subdirectory contains the second fits. The gate is a per-ion angular weight. The short mask records atoms touching the support of the local exponentials. Neither is a calibrated uncertainty. These are CPU reference calculators for small cells with no stress implementation.

## Training and evaluation

The CPU launcher uses persistent user services with disk logs under runs/hybrid_v2/switched-001. Run each command after the preceding output has been written. The optional independent stages can also run concurrently after their inputs are complete. Service names persist after completion. Restart failed services using the same unit and unchanged source to reuse compatible checkpoints.

```bash
bash research/hybrid_v2/switched/start.sh cache
bash research/hybrid_v2/switched/start.sh score
bash research/hybrid_v2/switched/start.sh verify
bash research/hybrid_v2/switched/start.sh md
bash research/hybrid_v2/switched/start.sh scan
bash research/hybrid_v2/switched/start.sh diagnose
bash research/hybrid_v2/switched/start.sh ordered
bash research/hybrid_v2/switched/start.sh expand
bash research/hybrid_v2/switched/start.sh sensitivity
bash research/hybrid_v2/switched/start.sh timestep
bash research/hybrid_v2/switched/start.sh response
```

Cache checkpoints hold eight geometries per part. The score and ordered stages fit four whole-melt folds and an all-training model per variant. Verify checks runtime parity, a directional derivative and interleaved single-thread CPU timing. The expanded scan reads the first four ordered melt paths and adds nine. The dynamics stages save restart states every 20 steps. Each initial MD row contains energy change in meV/atom, minimum distance in Å, peak force in eV/Å and angular support fraction. Each ordered row contains energy change, minimum distance and number of changes in angular activation.

## Check the evidence

After all stages finish, `bash research/hybrid_v2/switched/package.sh` copies the records and refuses to overwrite mismatched evidence.

Run these commands from the repository root with the framework environment active.

```bash
python -m hybrid_v2.switched.report
python -m pytest -q research/hybrid_v2/switched
```

The report checks model and trajectory digests, recomputes the contact summary and compares the file manifest to the stored record. The probe trajectories are signed force scans, separate from NVE trajectories. Success of the integrity checks does not constitute production validation.
