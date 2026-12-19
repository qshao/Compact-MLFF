# Python API

Import workflow functions from `compact_mlff.api`. Pass `pathlib.Path` objects, keep distinct output directories and use one writer per study. The command line and Python API share the same study implementation.

```python
from pathlib import Path
from ase.io import read
from compact_mlff import api

inputs = Path("example-inputs")
output = Path("example-output")
api.initialize(inputs, "demo")
config = inputs / "study.yaml"
policy, frames, plan = api.load_inputs(config)
print(plan["initial_calls"], plan["initial_cost"])
summary = api.run(config, output)
record = api.audit(output)
if record["winner"]:
    atoms = read(inputs / "argon1-valid.extxyz", index=0)
    with api.open_model(output / "model") as calculator:
        atoms.calc = calculator
        print(atoms.get_potential_energy(), atoms.get_forces())
else:
    print(summary["status"])
```

The example uses synthetic labels. Energy is in eV and forces are in eV/Å. The calculator is usable only within its context manager. Treat model files and installed plugin code as trusted inputs.

| Function | Use |
|---|---|
| initialize(directory, example) | Create a demo or molecule starter. The molecular example needs an engine profile. Use the CLI for geometry, adaptive and mixture starters |
| load_inputs(config) | Return the parsed policy, development frames and plan. Leave the original input files unchanged |
| run(config, out, gpu=None, resume=False) | Run a study synchronously. For persistent GPU work use the submit command |
| audit(out) | Check the study inventory, selection and export. Returns a summary including the winner or None |
| open_model(bundle, gpu=None) | Open a trusted bundle for ASE evaluation |
| generate(config, out), verify_generation(out) | Produce and verify a geometry-only shortlist |
| benchmark(config, out, seeds) | Compare four policies on stored labels at fixed atom count. Provide at least two different nonnegative integer seeds |
| confirm(config, study, external, out, gpu=None) | Evaluate a frozen development winner on separate, labeled confirmation groups |
| discover(), Candidate, Scorer | Discover and implement [ranking plugins](PLUGINS.md) |

An exception indicates an invalid request or execution failure. A completed study may return NO_MATCH. Preserve that record. Resume an interrupted study with its original files, software versions and policy. Begin a fresh study after a code upgrade.

## Uncertainty and revision

```python
from pathlib import Path
from compact_mlff import api

config = Path("runs/revision-input/study.yaml")
out = Path("runs/revision-python")
result = api.revise(config, out, seeds=[17, 41, 73], calibration_groups=19,
                    audit_slots=1, attempts=32, keep=4)
print(api.verify_revision(out)["summary"])
```

Prepare the inputs using the [uncertainty tutorial](UNCERTAINTY.md). For a lower-level analysis, use `RiskModel(training, labels, cfg, calibration=frames, calibration_labels=reserved)`. Keep training and reserved sources separate. Save `model.predict(frame)` and then call `model.observe(frame, label, prediction)`. Pass a list of observations to `reliability`. The reported bounds concern the radial model only.

## Portable development tools

See [portable studies](PORTABLE.md) for schemas and examples. The public namespace compact_mlff.api exposes ingest(recipe, out), dataset(root), preflight(root, engines=None), promote(registry, run, data, policy), rollback(registry), predict(registry, atoms, require_interval=False), application_checks(calculator, cases, checks) and catalog(). Supply pathlib paths, dictionaries for policies and ASE Atoms for structures. Only predict through the registry enforces the additional local support check. Existing open_model retains its original geometry checks.

## Grouped qualification campaigns

See [campaign design and evidence](SCIENCE.md). Call compact_mlff.api.campaign(config, out, **policy) with a stored development study and a fresh directory. Call compact_mlff.api.verify_campaign(out) before opening an eligible model. The campaign uses CPU regression and cached labels. Only verified development winners can enter the separate confirmation path.

## Automatic training

See [automatic neural training](AUTO.md) for options. Use `api.automate(config, out, options, database=path)`, `api.verify_auto(out)`, `api.retime(config, out, timings, blocks=6, repeats=50)` and `api.qualify(out, confirmation, decision)`. Pass paths as pathlib.Path objects. Use api.open_model as a context manager for a successful bundle.

## Native inference

The [runtime guide](RUNTIME.md) describes compact_mlff.runtime.Native, build, export_bundle and the C header. Native inference works without importing PyTorch. Replaying the numerical qualification procedure requires the original model environment.

## Inspect a transfer fit with ASE

After the [CPU transfer example](TUTORIAL.md#6-screen-a-stored-dataset-for-transfer), inspect a represented geometry using the implementation module below. This lower-level calculator is specific to screen/model.json. It has no registry support check or native export.

```python
import json
from pathlib import Path
from ase.io import read
from compact_mlff.science.transfer import Transfer

atoms = read("runs/solid/data/pool.extxyz", index=0)
atoms.calc = Transfer(json.loads(Path("screen/model.json").read_text()))
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

The energy is in eV and the force array has shape (atoms, 3) in eV/Å. A responsive model also requires PyTorch. Keep the stored charge and spin metadata when loading a frame.
