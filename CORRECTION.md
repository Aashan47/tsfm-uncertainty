# Corrections to the August 2026 release

The August 2026 version of this repository and of
[10.5281/zenodo.21848966](https://doi.org/10.5281/zenodo.21848966) reported results that a September
2026 audit withdrew. Every experiment was re-run. Six of the seven scripts turned out not to run at
all in a current environment, and four defects were found in the measurements themselves rather than
in the write-up.

This file lists what changed. `experiments/RESULTS.md` marks every superseded run inline.

## Withdrawn claims

### 1. "Online conformal restores coverage under drift." Withdrawn.

The August release reported that adaptive conformal inference lifted extreme-drift blocks from
**47.8% to 64.5%**. Both figures are withdrawn, for two independent reasons.

- That run stratified origins on the wrong statistic: the standard deviation of the last 20 points,
  rather than the paper's own shift score. Re-stratifying moved the native baseline by 11.6 points.
- The corrected re-run then proved to contain a **lookahead**. Origins advance one step while the
  forecast horizon is 12, so an unlagged calibration buffer shares 11 of its 12 values with the
  block it is scoring, and the alpha update is computed from a block overlapping the next target.

With all feedback lagged by the horizon, ACI lifts the most-drifted blocks from **59.4% to 66.6%**
against an 80% target. The lookahead alone was worth **12.5 points**.

It also does not "restore coverage" in any useful sense: it is wider than the native interval in
every bin while covering less in three of four.

### 2. "Coverage collapses monotonically." Withdrawn.

Pooled coverage runs 86.0% to 71.7% across shift quintiles, and only the most-shifted quintile is
load-bearing. No pairwise difference among the lower four bins survives a Bonferroni correction, and
their spread is no wider than the variation across relative horizons. Within datasets the cliff
shape belongs to m4_daily alone; the other three decline 3 to 5 points into the top bin.

### 3. "No static post-hoc conformal wrapper repairs it." Superseded, and narrowed.

Three wrappers were tested. There are now **eight**, five static and three sequential, including a
localized weighted conformal, a fixed-weight nonexchangeable scheme, and a persistence-keyed scheme
that runs no model at all. The scope is also narrower than the original claim: what is closed is
conformal keyed on a **scalar** shift summary, not post-hoc repair in general. Residual-model
conformal (SPCI, EnbPI) and true likelihood-ratio weighting are untested and remain open.

### 4. "Pretraining leakage does not inflate coverage, so the collapse is no artifact." Withdrawn.

The leakage comparison rested on four datasets against five, one against three on its
frequency-matched cut, was confounded by domain and frequency, and depended on an outcome-dependent
exclusion that flattered its own direction. It is too confounded to rest on. The scripts, logs and
JSONs remain in `experiments/rerun-2026-09/` for anyone who wants them; nothing is drawn from them.

### 5. Contamination disclosure corrected.

The earlier statement that **two of four** diagnosis datasets are in Chronos's documented in-domain
benchmark was wrong. It is **three of four** (m4_hourly, m4_daily, m4_weekly), 1,373 of 1,739
series. The earlier count came from a list that omitted m4_weekly entirely.

### 6. A figure asserted a claim the text had already retracted.

`fig_multimodel.png` was titled "Coverage collapse under shift is TSFM-wide". The evidence spans two
Chronos variants sharing a backbone and one vendor, which is within-family evidence. The figure has
been regenerated.

## Method defects found and fixed

| defect | effect |
|---|---|
| Monte Carlo budget too small | The empirical [q05, q95] of N draws cannot reach 90% even under perfect calibration: 81.7% at N=20, 86.7% at N=50, 89.5% at N=500. The published runs used N=20 and N=50, so part of the reported overconfidence was an artifact of the estimator. Everything is now at N=500. |
| Bootstrap clustered on the wrong unit | GluonTS emits rolling windows as separate test entries, so exchange_rate's 40 "streams" are five windows over 8 underlying series. Both bootstraps now cluster on the underlying series. |
| Grouping edges fit on calibration and test | The observable shift-bin edges were quantiles of the whole pool. They are now fit on the calibration halves only. |
| Width summarised as a mean of ratios | Native mean width differs by ~93,000x between the two online datasets, so a pooled ratio reported one dataset alone, and an arithmetic mean of per-dataset ratios was equally misleading. Widths are now median per-unit ratios, reported per dataset as well. |

## Provenance

Before September 2026, exactly one experiment had a machine-readable log and results file. Every
number now traces to a captured log and a JSON in `experiments/rerun-2026-09/`, and two `.npz`
files carry the per-series and per-origin records so that any reported interval can be recomputed
without running the models.
