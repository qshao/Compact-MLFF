# Charge redistribution and dipole response in MgCl₂

This development comparison uses only the original 256 training configurations (128 parent and outer-shell pairs from 13 melts). It follows the [paired loss study](../landscape/README.md). Every fit uses the same four whole-melt folds, 702 local features, core amplitudes of one, decay 7, normalized ridge penalty 0.0001 and energy and force objective. The offset and weights are fitted within each training fold. The 0.25 eV/Å signed contact floor uses training-melt contact probes only. Results are exploratory and cannot qualify a model on independent melts.

## Physical terms

The [small-cell reference solver](../../../src/compact_mlff/physics/ionic_response.py) adds a variational energy correction to the existing direct formal-charge Ewald model. It retains the damped induction kernel with width 1.1 Å, reciprocal index limit 10, and Mg and Cl polarizabilities of 0.08 and 2.0 Å³. For formal structure factor S and response ΔS, the reciprocal correction sums w times Re(S* ΔS) + |ΔS|²/2, with the star denoting complex conjugation. ΔS includes each ion's charge increment and the dipole contribution i k·μ, both multiplied by its phase. The formal charge energy is counted once.

A positive quadratic penalty controls charge motion. The Gaussian charge self energy remains included. Dipole diagonal terms use inverse polarizability minus the Gaussian dipole self field. The charge increments sum to zero separately for each species, preserving formal species totals. This global constraint permits redistribution between distant ions of the same species and excludes net Mg-to-Cl transfer. Charge increments are model variables. No electronic population data were used.

The dense double-precision solver minimizes this positive quadratic problem with Cholesky factorization. Forces use the stationary energy derivative at fixed optimal response. The detached solution is appropriate for first spatial derivatives. Differentiating these forces again would omit response derivatives. The implementation constructs a dense reciprocal design and a 4N by 4N matrix. It is a small-cell research reference with no large-system or GPU performance claim.

| Code | Contribution beyond local geometry and repulsive core |
|---|---|
| local | None |
| formal | Formal-charge Ewald |
| direct | Formal plus field-only induction |
| three | Formal plus three induction iterations, the prior baseline |
| dipole | Formal plus converged dipoles |
| charge2 | Formal plus charge redistribution at hardness 2 Å⁻¹ |
| uncoupled2 | Formal plus separately minimized dipole and charge corrections |
| coupled2, coupled8 | Formal plus joint charge and dipole solution at hardness 2 or 8 Å⁻¹ |

Hardnesses are exploratory settings. The two joint variants test the effect of restricting charge motion. The independent sum omits the charge–dipole cross interaction. All corrections are recomputed for compressed contact probes. The existing three-iteration metrics and fold identities must reproduce before exporting results.

## Reproduction

Use the [MS8 workstation environment](../ms8/README.md) and retained training archives, contact matrices, direct Ewald cache and frozen baseline. Submit each CPU service once from the project root. The comparison waits for the cache completion receipt. The cache resumes per training frame or contact group. Logs and raw records are in runs/hybrid_v2/ionic-response-001.

```bash
export PYTHONPATH="$PWD/research/molten_salt:$PWD/src:$PWD/runs/latent/lib:$PWD/research"
export CUDA_VISIBLE_DEVICES="" COMPACT_MLFF_ROOT="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash research/hybrid_v2/ionic_response/start.sh cache
bash research/hybrid_v2/ionic_response/start.sh compare
.venv/bin/python -m hybrid_v2.ionic_response.benchmark
.venv/bin/python -m pytest -q research/hybrid_v2/ionic_response
```

The benchmark uses the same local weight vector in each timing call and randomizes model order on eight 96-atom training frames after one warm-up per mode. Its CPU medians include neighbor construction, energy and force differentiation, and the extra graph construction used by the new reference terms. It checks each added contribution against the cached regression inputs. The common timing vector is never used for the accuracy comparison. These costs do not establish LAMMPS step times.

## Findings · December 21, 2026

The [nine-way comparison](RESULTS.md) reproduced all prior baseline metrics. Joint charge and dipole response at hardness 8 lowered the central Mg response error from 0.022312 to 0.016860 eV/Å (24.4%) and force component RMSE from 0.05309 to 0.04778 eV/Å (10.0%). Both improved in all four folds. At hardness 2 the joint response error was 0.017406 versus 0.024698 for independently summed corrections. Solving dipoles alone to convergence changed the three-step response error by less than 0.000001 eV/Å. The evidence favors coupling in this comparison. The two hardness settings do not establish an optimum.

The [model diagnostics](results.json) list maximum absolute charge increment, maximum dipole norm, largest linear residual and largest net force norm in that order under checks. For coupled8 these are 0.02993 e, 0.6460 eÅ, 8.33 × 10⁻¹⁶ and 2.52 × 10⁻¹⁴ eV/Å on training configurations. The [CPU measurements](timing.json) gave 662 ms per coupled8 call versus 546 ms for three iterations, a 21% increase in this reference implementation.

**All nine variants failed the 0.8 eV/Å maximum error gate.** The [contact diagnosis](contact.json) identifies the same development frame, mgcl2-9207-13450-outer, for three and coupled8. Their largest errors are on Cl 62 and Mg 42 respectively, using zero-based indices. These ions form the pool's shortest Mg–Cl contact at 1.95469 Å. Their separation was 2.01019 Å in the parent. The central Mg monitored for the response is atom 21. The error at the contact rose from 0.87436 to 0.92084 eV/Å when comparing each model's worst atom. This association alone does not identify a cause.

Keep current defaults. Next, test whether short-range damping of the added response terms or a revised repulsive core controls the compression error while preserving the central response gain. Keep the failing pair in the benchmark. Independent qualification, dynamics, and LAMMPS timing remain outstanding. No MS9 or MS10 qualification is claimed.

Rebuild the table with `python research/hybrid_v2/ionic_response/report.py runs/hybrid_v2/ionic-response-001`. To check the contact using the archived results and original training pool, run `python -m hybrid_v2.ionic_response.contact` in the environment above.
