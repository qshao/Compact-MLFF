# Troubleshooting and frequently asked questions

## Why is the command missing?

Activate the environment used for installation. Run `python -m pip show compact-mlff`, `python -m pip check` and `command -v compact-mlff`. If the script is outside the environment, run `python -m compact_mlff.cli --version` to check the interpreter. Install from the repository root with Python 3.11 or later on Linux.

## Can I work offline?

After installation the CPU demo and materials examples work offline. The pinned wheel list under docs/v1 applies to CPython 3.11 on Linux x86_64. Use the standard install on other supported Python versions. If a notebook cannot import the package, check `sys.executable` in its kernel and launch Jupyter from the activated environment.

## Why did the study return NO_MATCH?

Inspect the stop reason, coverage, worst error ratio and rejected profile checks in report.json. A ratio above one exceeds a limit. A passing error ratio can still fail a coverage or model resource gate. No model is exported in that case. Review the development data and physics before starting a new study. Keep independent checks sealed.

## Why did a stored dataset fail to load?

Each ExtXYZ frame needs total energy in eV, Cartesian forces in eV/Å, a matching method ID, a role and a source group. Inspect one frame with ASE. Check for duplicated structures, shared pool and validation groups, inconsistent charge or spin and mixed boundary conditions. Use separate original trajectories for separate roles. Never rename a holdout to get past the checks.

## Can I resume after interruption?

Run `compact-mlff study status result` and repeat the original run command with `--resume` only for an interrupted study with the original contract. A completed directory is immutable. Changed data, software or plugin fingerprints require a new directory. For a GPU worker, use the corresponding submit command with the original physical GPU and check its service log first.

## What if verification fails?

Restore the complete original directory from a trusted copy. Do not regenerate checksums to silence the error. A standalone model needs the whole model directory. Use study verify on the parent study and the Python open_model context manager for the bundle.

## Can I run the wheel on a GPU?

The base wheel supplies adapters. Install and check the separate [engine prerequisites](GPU.md). Use the source tree and set COMPACT_MLFF_ROOT for local profiles. A stock CPU xTB executable cannot satisfy GPU evidence checks. Use the CPU demo if the external programs are unavailable.

## What should I include in a bug report?

Include the package version, Python version, OS, smallest synthetic reproduction and sanitized error. Remove usernames, credentials, host paths and private data. A failed scientific check is worth reporting with its method, units and thresholds.

## Why did an import stop before training?

Check `compact-mlff portable inspect DIRECTORY` for quarantine reasons, the next action and readiness. Review the units and trajectory groups in the source recipe. Create a new import after correcting the source. See the [import contract](PORTABLE.md#import-contract).

## Does the model learn from stress and molecular dipoles?

The importer preserves these fields when supplied. The default study trainers fit energies and forces. The [scientific campaign](SCIENCE.md) can additionally fit stress or a fixed-charge molecular electrostatic term from dipoles. The [additional-label proposal](DFT_SUPERVISION.md) explains how to compare new losses and which conventions to record.

## Why does prediction abstain?

The registry checks the chemistry, size and local environment of every query against the training examples. Inspect the reasons and atom distances. Requiring an interval also triggers abstention because the registry has no validated prediction intervals. The grouped bounds from a [revision experiment](UNCERTAINTY.md) belong to that experiment and estimator.

## Does uncertainty-guided acquisition save DFT calls?

The [four development pilots](RESULTS.md) found no consistent advantage over random selection at matched budgets. The replay uses stored observations. Generated proposals do not initiate new reference jobs.

## Why did a guarded campaign stop even though the model passed tuning?

Tuning measures error on stored groups. A trajectory can still reach an unsupported geometry. Check campaign.json for the stop reason, inspect the final round and [replay the campaign](CAMPAIGN.md). STOP_UNSUPPORTED can leave proposals without labels. ROLLBACK retains the incumbent after a failed candidate check and keeps the label debit.

## Why are transfer tables empty or marked UNSUPPORTED?

A single phase or empirical formula leaves no second class for comparison. UNSUPPORTED indicates insufficient training coverage after exclusion. Check source groups, elements and electronic states in the [transfer recipe](REPAIR.md). A low development ratio alone cannot qualify unseen chemistry.
