# Compact-MLFF

**1.0.0rc2 · Research software for designing compact machine-learned force fields**

Which structures should you label next, which reference is adequate, and how small can a model be while meeting your limits? Compact-MLFF records these decisions in a bounded iterative study. It can also record that none of the candidates qualified. No validated potential ships with this release.

## First study

From the extracted portable source directory on Linux with Python 3.11 or newer, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
compact-mlff study init demo
compact-mlff study plan demo/study.yaml
compact-mlff study run demo/study.yaml result
compact-mlff study verify result
```

Open `result/report.html`. This synthetic example uses an analytic Morse potential and runs offline after installation. For a wheel installation replace the install line with `python -m pip install /path/to/compact_mlff-1.0.0rc2-py3-none-any.whl`.

- [Tutorials and input conventions](docs/v1/TUTORIAL.md)
- [Python API](docs/v1/API.md)
- [Architecture and data flow](docs/v1/ARCHITECTURE.md)
- [Plugin API and working example](docs/v1/PLUGINS.md)
- [Contributing](CONTRIBUTING.md) and [third-party notices](THIRD_PARTY.md)
- [Engineering review](docs/v1/REVIEW.md) and [scientific evidence](docs/v1/MANUSCRIPT.md)

The portable surface is the CPU `study` workflow. GPU adapters and legacy research commands require separate provisioning. The earlier water dimer confirmation missed its force threshold. Independent evaluation remains essential.
