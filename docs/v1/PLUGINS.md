# Version 1 ranking API

An installed Python distribution can supply one callable per entry point. Only install trusted packages. Python extensions run with the user's privileges. Read-only inputs prevent accidental mutation of ordinary records, and provide no process isolation.

## Try the example

```bash
python -m pip install ./examples/novelty
compact-mlff study plugins
python examples/run_plugin.py novelty-run
compact-mlff study verify novelty-run/result
```

The example adds a novelty bonus to the default score. Compare acquisition rows in report.json with the unmodified demo. To activate the same policy in a full study YAML add this top-level section.

```yaml
plugins:
  acquisition:
    name: novelty
    options: {bonus: 0.5}
```

## Write a scorer

Copy the example package, change its distribution and entry point names, and register a callable accepting one `compact_mlff.api.Candidate`. Its fields are stage, id, metrics and options. Mappings and lists become read-only mappings and tuples. Return a finite real number. Larger scores win within the applicable constraints. Use deterministic functions of the supplied values. A candidate may be scored repeatedly as the shortlist changes.

| Group following compact_mlff.v1. | Available metrics include | Constraint |
|---|---|---|
| generation | default_score, novel_fraction, mode, estimated_cost | Admissible geometries within mode priority. Also available to standalone generation |
| acquisition | default_score, system, cost, logdet_gain, novel_fraction, error_ratio | Affordable candidates after coverage prioritization |
| reference | target, cost, checks | Only passing static calibration methods. Incompatible with adaptive fidelity |
| model | bytes, iteration, architecture, passed | Passing assessments only. Export also requires study eligibility |

Discovery reads metadata without loading callbacks. A selected name must resolve exactly once. Unknown stages, noncallable objects and invalid scores fail the study. Options must serialize to JSON. The contract records the entry point, distribution version and implementing module digest. Restart requires matching provenance. Verification reads saved evidence without executing the scorer. Pin dependencies separately since the digest covers one module. Keep raw labels, files, network calls and external calculators out of ranking plugins.

This API changes ordering. New descriptors, calculators, training algorithms and trajectory generators still require code integration and tests.
