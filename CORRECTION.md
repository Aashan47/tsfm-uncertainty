# Correction notice, September 2026

The shift-axis experiment was rerun with per-bin sample sizes, bootstrap confidence intervals and a
trend test. Several claims in the original release did not survive. They are listed here in full,
and `experiments/RESULTS.md` marks every superseded run inline.

Nothing here was fabricated and no number was invented. The original run reproduces to within about
0.3 points on a different library version and a larger sample. What changed is what the numbers
support.

## Corrections

| Original claim | Corrected |
|---|---|
| The native interval is "well-calibrated in-distribution" | Pooled coverage is 81.1% at a nominal 80%, and **two of the four datasets sit slightly below nominal** (81.3 / 79.2 / 78.6 / 86.4). "Near nominal in aggregate" is accurate; "well-calibrated" was not. |
| A **monotone** collapse, 86.2% → 71.5% | 86.0% → 71.7%, and **not monotone**. Across the lower four shift quintiles coverage is 86.0/82.8/82.7/82.0, a spread of 4.0 points that is no wider than the 4.4-point lead-time variation. Only the top quintile is load-bearing. |
| A "14.8-point" collapse | 14.3 points. The original 14.8 was an arithmetic slip: it was the drop *between bins*, not the distance below the 80% target, which is 8.3. |
| The lead-time cut is "~flat (79-85%), no trend" | Lead time is **not inert**. Its best and worst bins have disjoint confidence intervals, and three of five bins sit just below nominal. What supports "shift, not horizon" is effect size (4.4 points versus 14.3, and a worst bin 1.0 point below nominal versus 8.3), not inertness. |
| "The collapse is **TSFM-wide**" | Evidence spans **two Chronos variants that share the T5 backbone and pretraining corpus**. This is a within-family result. Establishing a class-level claim needs an independently pretrained model. |
| Coverage is "far less leakage-sensitive than accuracy" | The two cannot be ranked on this evidence. Leakage does not *inflate* coverage on any of three cuts (gaps -2.4, -7.0, -13.3 points), but the documented accuracy effect did not reproduce here either, and the comparison is confounded by domain and frequency. Absence of evidence, not demonstration of absence. |
| The oracle result "proves" the failure is fixable miscalibration | It indicates this **on a single run**. Only the shift experiment carries error bars. |
| Online ACI "restores" coverage | It **partially** restores it: 47.8% → 64.5% in extreme-drift blocks against an 80% target, at 1.00x width at the multi-step horizon. The 40%-narrower figure comes from the one-step run. |

## What is new

- `experiments/shift_coverage_ci.py` — the rerun. Produces every number in the diagnosis section,
  with per-bin n, bootstrap 95% CIs (2,000 resamples of series within a bin), pairwise z-tests with a
  Bonferroni note, a weighted trend test, a five-draw subsample check, and a lead-time cut computed
  with the **same** estimator so the two panels are comparable.
- `experiments/shift_coverage_ci_2026-09-03.log` and `shift_coverage_ci_results.json` — its log and
  machine-readable output.
- `figures/fig_shift_collapse.png` — regenerated with error bars on both panels and a matched y-range.

## Honest limits that remain

Only the shift experiment carries error bars. The conformal-fix table, the multimodel comparison, the
ACI result and the leakage cuts are single runs reported as point estimates, and in the high-shift bin
the deployable schemes differ from native by only 0.2 to 1.1 points, which cannot be distinguished
from noise. The shift score's denominator, sigma(context), places quiet-context series in the top bin
by construction; this is acknowledged and not ruled out.

## Note on the environment

`chronos-forecasting` 2.x renamed the `context` argument to `inputs`, which is why
`shift_coverage_ci.py` differs from the older `shift_coverage.py` at that call. The original
environment no longer existed and was rebuilt.
