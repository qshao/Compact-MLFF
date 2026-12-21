# Reproducing the MgCl₂ factorial study

Use the [Hybrid V2 environment](../README.md) with the original [ordered models](../switched/README.md), training archives and audited MS8 QE installation. All research modules are under research/hybrid_v2/perturb. Only GPU inference needs CUDA PyTorch. On the workstation use the repository root as working directory.

## Inference

For a periodic neutral MgCl₂ ASE Atoms object, load one FP64 model with the desired device. The shared workstation requires an idle GPU and exclusive lease. The example assumes one GPU is visible.

```python
from hybrid_v2.perturb.device import DeviceHybrid

atoms.calc = DeviceHybrid(
    "research/hybrid_v2/perturb/evidence/original/model-short.json",
    device="cuda:0",
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

The CPU reference uses the same bundle with device="cpu". There is no automatic CPU fallback for CUDA requests. The calculator supports energy and forces. The full-training fits are in original, additional and response. Use fold checkpoints only for the matching excluded melts.

## Campaign

The service launcher targets this workstation and writes logs and checkpoints to runs/hybrid_v2/perturb-001. Keep the same sources and device assignments on resume. A completed QE receipt is reused after verification. An interrupted SCF calculation requires a new attempt. The fitting and GPU replay services wait for their input records.

```bash
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m hybrid_v2.perturb.plan
bash research/hybrid_v2/perturb/start.sh label 0
bash research/hybrid_v2/perturb/start.sh bench 1
bash research/hybrid_v2/perturb/start.sh design
```

After the benchmark finishes on GPU 1, run the remaining services. GPU leases serialize competing jobs. The fitting step uses CPUs.

```bash
bash research/hybrid_v2/perturb/start.sh label 1
bash research/hybrid_v2/perturb/start.sh fit
bash research/hybrid_v2/perturb/start.sh verify 1
# After the fit service finishes
bash research/hybrid_v2/perturb/start.sh contacts
```

After GPU replay finishes, package the evidence and run the tests.

```bash
.venv/bin/python -m hybrid_v2.perturb.report
.venv/bin/python -m pytest -q research/hybrid_v2/perturb
```

The package contains the exact geometries, parsed QE results and XML audit records, input and output hashes, CPU and CUDA timings, fold weights, numerical predictions, trajectory summaries and restart states. Raw SCF scratch and engine logs remain local. To recheck packaged slope calculations and identity links without running QE, use the research environment and run the following code.

```python
from hybrid_v2.perturb.report import HERE, report
from compact_mlff.study.storage import read, sha256

for name, digest in read(HERE / "manifest.json").items():
    assert sha256(HERE / name) == digest
assert report(HERE) == read(HERE / "slopes.json")
```
