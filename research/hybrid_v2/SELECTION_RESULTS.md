# Does configuration selection explain the apparent improvement?

**Partly.** The original NaCl development RMSE of 0.0417 eV/Å was optimistic for the broader temperature and density range. The larger basis still reduced average error in most melts. The 90% compression improvement was specific to one path.

[Audit protocol](SELECTION_AUDIT.md) · [Per-melt CSV](curves/audit/melts.csv) · [NaCl folds](curves/audit/nacl.json) · [MgCl₂ folds](curves/audit/mgcl2.json) · [Contact comparisons](curves/audit/contacts.json)

## Whole melts held out

We removed each melt in turn, including all its perturbed structures. Within the remaining data we chose regularization separately for each model using only inner training folds. The two representations shared the same training and evaluation sets. There were no overlapping group IDs, configuration IDs or matching species-pair distance signatures (rounded to 0.00001 Å) between training and routine or stress development data. The original routine NaCl validation times were evenly spaced, and the MgCl₂ times were fixed at 11.5 and 18.5 ps.

The main comparison below uses ordinary configurations only. Each melt contributes equally to mean squared component error before taking the square root. The largest training sets have 240–242 NaCl or 236–240 MgCl₂ labels. These refits are different from evaluating one frozen 256-frame model. The random subsets use three fixed seeds per held melt. Mg partners stay together. All errors are in eV/Å.

| Training frames | NaCl 372 | NaCl 702 | MgCl₂ 372 | MgCl₂ 702 |
|---|---:|---:|---:|---:|
| 32 | 0.07053 | 0.08085 | 0.07658 | 0.07510 |
| 64 | 0.06240 | 0.06351 | 0.06869 | 0.05915 |
| 128 | 0.05829 | 0.05712 | 0.06417 | 0.05253 |
| All remaining | 0.05630 | 0.05362 | 0.06329 | 0.05146 |

With all remaining labels, the 702-coefficient model improved on 15 of 18 NaCl melts and all 13 MgCl₂ melts. Its RMSE was at or below 0.05 on 11 of 18 and 5 of 13 respectively. Including perturbed frames gives 0.05743 for NaCl and 0.05230 for MgCl₂. The worst natural-frame atomic vector error reached 2.220 for NaCl and 0.440 for MgCl₂. Five NaCl melts breached 0.8. One MgCl₂ melt exceeded that limit when outer-shell perturbations were included (0.874).

## Where the first split was favorable

Six NaCl training melts were available at each condition. The original validation melt used 1150 K and nominal density.

| NaCl condition | 372 coefficients | 702 coefficients |
|---|---:|---:|
| 1150 K, nominal density | 0.05011 | 0.04468 |
| 1350 K, 95% density | 0.06590 | 0.06336 |
| 1250 K, 105% density | 0.05154 | 0.05111 |

Temperature and density vary together, so this does not isolate either cause. In a supplemental frame-level check, fixed-time anchors were easier than diversity-selected frames in NaCl (0.04630 versus 0.05429) and close in MgCl₂ (0.05098 versus 0.05153). Within the highest quarter of ordinary frames by peak DFT force the larger basis still improved NaCl (0.07465 to 0.07064) and MgCl₂ (0.06665 to 0.05378). These frame-level numbers weight frames equally. See [NaCl frames](curves/audit/nacl-frames.json) and [MgCl₂ frames](curves/audit/mgcl2-frames.json).

## Stress coverage

For each held parent, the comparison at fixed ridge 0.0001 repeated the replacement of ordinary labels by available compression labels 20 times. The metric is the worst atomic vector error across all three separations using the 702-coefficient model.

| Held melt | Available contact labels | Ordinary | Median after swap | Range after swap | Reduction |
|---|---:|---:|---:|---:|---:|
| 7402 | 3 | 2.661 | 1.332 | 1.324–1.378 | 50% |
| 7403 | 3 | 3.723 | 0.419 | 0.391–0.432 | 89% |
| 7404 | 6 | 4.385 | 0.434 | 0.400–0.441 | 90% |

All 60 larger-basis substitutions reduced the maximum and produced repulsive separating forces at all three distances. Only three distinct paths were tested. The smaller basis showed almost no gain on 7402 and worsened its maximum in three swaps. The different budgets and the different parents prevent attributing the full spread to selection alone.

## Limits and reproduction

These are retrospective checks on a geometry-selected pool. No sealed final labels entered training, selection or this audit. No new random DFT sample was generated. Before deployment, freeze both models and label fresh, uniformly sampled independent melts across each state, with a separately declared stress set. Report each condition and all failures.

After [preparing training Jacobians](curves/README.md), run the following in the same environment.

```bash
python -m hybrid_v2.selection_audit nacl
python -m hybrid_v2.selection_audit mgcl2
python -m hybrid_v2.contact_audit
python -m hybrid_v2.anchor_audit
python -m hybrid_v2.audit_summary
```
