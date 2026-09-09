# Trustworthy Uncertainty for Frozen Time-Series Foundation Models

*When Does a Frozen Time-Series Foundation Model's Uncertainty Fail, and What Actually Fixes It?*

**Aashan Javed** · Independent Researcher · [ORCID 0009-0005-0820-6243](https://orcid.org/0009-0005-0820-6243)
Deposit: [10.5281/zenodo.21848966](https://doi.org/10.5281/zenodo.21848966)

Open time-series foundation models (TSFMs) are deployed zero-shot with their native quantile
outputs read as calibrated prediction intervals. This repository asks a reliability question they
are not evaluated on: **does that uncertainty stay trustworthy under distribution shift?**
Everything runs on a single Apple-silicon laptop with public GluonTS data at zero API cost.

> **Substantially corrected, September 2026.** The August 2026 version of this repository claimed
> that online conformal restores coverage under drift. **That claim is withdrawn.** So are three
> others. Every experiment was re-run, and four defects were found in the measurements themselves.
> See [`CORRECTION.md`](CORRECTION.md) for the full list and the evidence.

## Headline findings, as they now stand

1. **Diagnosis.** Frozen Chronos-Bolt's native 80% interval sits near nominal in aggregate (81.1%)
   and then **fails on the most-shifted fifth of series**, dropping to 71.7% with a bootstrap CI
   entirely below target. Only that top quintile is load-bearing: no pairwise difference among the
   lower four bins survives a Bonferroni correction, and their 4.0-point spread is no wider than the
   4.4 points seen across relative horizons. **That cliff shape is pooled.** Within datasets it
   belongs to m4_daily (a 14.6-point drop into the top bin); the other three decline 3 to 5 points.

2. **A second Chronos variant fails differently.** Chronos-T5 at a nominal 90% is overconfident even
   pooled (71.7-72.1%) and declines in a graded rather than a top-quintile shape, so the shape claim
   is Chronos-Bolt's alone. Both models share a T5 backbone and one vendor, so this is within-family
   evidence and not a claim about TSFMs as a class.

3. **Negative result.** None of **eight fixed-rule conformal wrappers** repairs the pooled
   conditional under-coverage detectably: five static (global, normalized, shift-keyed, localized
   weighted, persistence-keyed) and three sequential (static split, trailing window, fixed-weight
   nonexchangeable). An oracle grouping on the *realized* shift does lift it, by +8.5 points
   [+6.3, +11.0], so the failure is fixable miscalibration rather than irreducible difficulty. The
   oracle pays for it: it widens the failing bin by 8% while narrowing the calm bins by 3 to 11%.
   The fixed-rule arms move width by at most 7% anywhere, which is the mechanical reason they cannot
   deliver a repair they never pay for.

4. **The online remedy buys one bin and loses two.** With all ACI feedback lagged by the forecast
   horizon, adaptive conformal inference lifts the most-drifted blocks from 59.4% to **66.6%**
   against an 80% target. It is wider than the native interval in **every** bin while covering less
   in three of four, so it is not a redistribution and it does not restore coverage.

5. **A trap worth knowing about.** With one-step origins and a 12-step horizon, an unlagged
   calibration buffer sees 11 of the 12 values it is scoring. That lookahead alone is worth
   **12.5 points** of apparent improvement. Anyone evaluating online conformal on rolling origins
   should check for it.

## What is in here

```
experiments/
  shift_coverage_ci.py + .log + .json   the diagnosis
  RESULTS.md                            results of record, with retraction markers
  rerun-2026-09/                        READ ITS README FIRST
    <script>.py                         API-ported, seedable, JSON-dumping
    <script>_2026-09-09.log             captured stdout of the run of record
    <script>_results.json               every reported number
    conformal_fix_per_series.npz        per-series coverage, dataset labels, per-bin widths
    online_multistep_per_origin.npz     per-origin records for the online experiment
    output/                             regenerated figures
figures/                                the four figures used in the paper
paper/                                  manuscript source, PDF, bibliography, checklist
related-work.md                         prior-art map, with its own verification flags
```

Every number in the paper traces to a log and a JSON in `rerun-2026-09/`. The two `.npz` files let
any reported interval be recomputed without running the models.

## Reproducing

Python 3.13, `chronos-forecasting` 2.x, `gluonts`, `torch`. One machine, no GPU required; the runs
of record were made on Apple Silicon with MPS. All datasets are public via GluonTS.
See `experiments/rerun-2026-09/README.md` for per-script commands and runtimes.

`chronos-forecasting` 2.x renamed `predict_quantiles(context=...)` to `inputs=...`, which is why the
August 2026 scripts no longer run. The ports are auditable by diffing against the originals.
