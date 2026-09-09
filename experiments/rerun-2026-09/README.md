# Provenance reruns, 2026-09-03, extended 2026-09-04

## Why this folder exists

Before this rerun, exactly one Paper 3 experiment (`shift_coverage_ci.py`) had a machine log and a
results JSON. The other six traced only to hand-written tables in `experiments/RESULTS.md`, and every
one of them contributes numbers to the FMTS submission. `07-EXPERIMENTS-INVENTORY.md` flagged this as
the portfolio's remaining provenance gap. This folder closes it: every number the paper quotes now
traces to a log and a JSON produced by a script that still runs.

A second reason emerged immediately. The four Chronos-Bolt scripts **could not run at all** in the
current environment. `chronos-forecasting` 2.x renamed the `predict_quantiles` argument `context` to
`inputs`, and the July scripts were written against 1.x. That is why they had no logs: the
environment that produced their numbers no longer existed.

## What was changed, and what was not

The originals in the parent directory are **untouched**, so the port is auditable by
`diff ../<script>.py <script>.py`. Only three kinds of change were made:

1. `predict_quantiles(context=...)` renamed to `predict_quantiles(inputs=...)` (chronos 2.x API).
   Affects `seed_coverage.py`, `conformal_fix.py`, `online_conformal.py`, `online_multistep.py`.
   `multimodel_diagnosis.py` and `leakage_axis.py` call `predict()` positionally and needed no change.
2. A JSON dump of every reported number, plus per-bin sample sizes that the originals printed only
   as aggregates or not at all.
3. A `SEED` environment variable in the two sampling-based scripts. **The originals set no seed**, so
   their published numbers came from a single unseeded draw and are not exactly reproducible. Each
   was rerun over three seeds to measure that.

**No experimental logic, constant, dataset, split or metric was altered in the original ports.**
**Two new arms were ADDED on 2026-09-09**, after a review found two uncited prior works on shift:
a localized **weighted** conformal in `conformal_fix.py` (Gaussian kernel on the model's observable
predicted shift, bandwidth 0.5 sigma over the calibration half) and Barber's fixed-weight
**nonexchangeable** conformal in `online_multistep.py` (geometric decay rho=0.99 over the lagged
buffer). Both are deployable and use no future information. Neither repairs the collapse:
weighted reaches 72.4% in the high-shift bin, paired +1.0 [-0.7,+2.8]; nonexchangeable reaches 59.4%
in the extreme bin, paired -0.1 [-4.4,+4.0]. A direct paired contrast ACI minus windowed-CQR was
also added: **+4.8 [+2.5,+7.6]**, Bonferroni-adjusted over 28 intervals **[+1.3,+9.8]**, at 200,000
resamples of underlying series.

**Added 2026-09-09 (rounds 10-12).** Both scripts compute Bonferroni-adjusted paired intervals in
the failing bin at 200,000 resamples, each over its own declared family: **30** paired cells for
`conformal_fix.py` (6 schemes x 5 bins) and 28 for `online_multistep.py`. They are what the paper's
negative bound is read off. **Current bound, stated separately per experiment because the units
differ:** the five static arms, on 109 independent test series, exclude repairs above **+2.7**
unadjusted and **+3.9** adjusted; the three sequential arms, on 55 clustered series, exclude only
**+6.9** and **+9.8**. The oracle survives adjustment (+8.5, **[+5.09,+12.56]**); ACI against native
does not (+7.2, **[-0.61,+15.90]**), while the primary ACI-vs-window contrast does.

Three method repairs came out of the round-11 and round-12 gates, all of which moved numbers:

- **Clustering unit.** GluonTS emits rolling windows as separate test entries, so exchange_rate's 40
  entries are 5 windows over **8** underlying series. Both bootstraps now cluster on
  `(dataset, item_id)`. Calm bins lose about a third of their apparent units; the extreme bin is 57
  entries = **55** series.
- **Observable grouping edges** in `conformal_fix.py` were fit on calibration AND test, pooled. Now
  calibration-only. (The oracle's edges are deliberately still fit on the whole pool; it is an
  oracle, and the paper now says so where it uses it as a positive control.)
- **Width summaries** were an arithmetic mean of per-dataset ratios in `conformal_fix.py` and a
  ratio of pooled raw widths in `online_multistep.py`. Both are wrong here: mean native width is
  0.018 on exchange_rate and 1693 on m4_hourly, a factor of ~93,000, so a pooled ratio reports
  m4_hourly alone. Both are now the **median per-series (or per-origin) ratio**, with per-dataset
  ratios reported alongside.

Each arm in `online_multistep.py` seeds its own RNG, so adding an arm cannot move another arm's
interval. The weighted arm's uninformative-interval count (**0 of 600 test series**) is in both the
log and the JSON. Per-series and per-origin records are deposited as
`conformal_fix_per_series.npz` and `online_multistep_per_origin.npz`, so every interval in the paper
is recomputable without rerunning the model.

## Results: what reproduced and what did not

Run on the venv at `../.venv-p3` (Python 3.13.14, torch 2.14.0, chronos-forecasting 2.3.1, MPS).
All GluonTS datasets and both model checkpoints were already cached, so no network was needed.

### Deterministic scripts: exact reproduction

These four use Chronos-Bolt's quantile head with no sampling and no RNG. Every number the paper
quotes from them reproduced **exactly**, to the last reported decimal.

| script | key numbers | status |
|---|---|---|
| `seed_coverage.py` | 82.1 / 63.2 / 42.2% at nominal 80/60/40; MPIW 1629.8 / 981.7 / 587.7 | exact |
RETRACTED-VALUE. | `conformal_fix.py` | Table 1: the July five-column version reproduced exactly. **Now seven columns**: a localized weighted arm and a persistence-keyed arm were added 2026-09-09. Current low row 88.0/84.7/85.9/83.9/85.1/85.8/84.8, high row 71.4/71.6/70.3/72.1/72.4/71.3/79.9. Also emits per-cell and PAIRED bootstrap CIs and a persistence-null mechanism test. | current |
RETRACTED-VALUE. | `online_multistep.py` | **TWICE SUPERSEDED 2026-09-04.** (a) The July numbers (native 47.8%, ACI 64.5%) reproduced exactly but stratified on `|dmean| / std(last 20 points)`, not the paper's `|dmean| / sigma(context)`. (b) The corrected-statistic rerun then proved to have a **lookahead leak**: origins advance 1 step with H=12, so the calibration buffer held the previous block, sharing 11 of 12 values with the current target, and ACI's alpha update was computed from a block overlapping the next target in 11 steps. `native` and `static-split` never touch the buffer and are clean; `windowed-CQR` and `ACI` were not. **Final, leak-free (all feedback lagged by H):** native 59.4%, static-split 58.3%, windowed-CQR **61.8%**, ACI **66.6%** against an 80% target. Unlagged the same arms read 69.0% and 79.2%, so the lookahead alone was worth 12.5 points. Both are reported. | current |
| `online_conformal.py` | local-dev 11.1 / 9.6 / 8.0 / 6.4; marginal 88.6 / 81.5 / 80.8 / 80.1; width 0.61x | exact |

### Sampling scripts: reproduce in direction, not to the decimal

| script | paper | rerun over seeds 0, 1, 2 |
|---|---|---|
RETRACTED-VALUE. | `multimodel_diagnosis.py` | Chronos-T5 82% low shift to 50% high, overall 69.3% vs nominal 90% at an unseeded N=50 | at the corrected N=500 budget, seeds 0-2: overall **71.7-72.1%**, low-shift 85.3-85.5, high-shift 52.1-53.1 (`*_n500.json`). Seasonal-naive is deterministic and reproduced exactly (75.1 overall, 81.6 to 57.3). Use the `_n500` files; the others are the superseded budget. |
RETRACTED-VALUE. | `leakage_axis.py` | gaps -2.4 / -7.0 / -13.3 points on the three cuts | at the corrected N=500 budget: all-series -2.2 to -2.6, low-shift -8.7 to -8.9, frequency-matched -14.8 to -15.4, stable in sign across seeds. **Not used in the paper** (section cut); retained here. |

### The findings that changed the paper

1. **The sampling budget was too small to measure what it claimed.** The empirical `[q05,q95]` of N
   draws cannot reach 90% even under perfect calibration: 81.7% at N=20, 86.7% at N=50, 89.5% at
   N=500 (`shift_estimator_ceiling.py`, 400k replicates). The published runs used N=20 and N=50, so
   much of the reported "overconfidence" was an artifact of the estimator. Everything is now at
   N=500, and the sign instability seen at N=20 was estimator noise.
2. **The online experiment stratified on the wrong statistic** (see the table above). Rerun on the
   paper's own score the result changes substantially, and a control arm shows the alpha loop
   deserves about half the credit it was given.
3. **The stated mechanism was wrong, and so was the first correction.** The paper explained the
   negative result by asserting the frozen model cannot see the shift coming. `conformal_fix.py`
   measured it: Spearman rho = 0.67. But that statistic was **uncontrolled**, since predicted and
   realized shift are ratios sharing a subtrahend and divisor. Against an information-free
   persistence null (also now in the script) the gain over null is +0.55 / +0.53 / +0.20 on three
   datasets but only **+0.02 on m4_daily**, the dataset that dominates the collapse. So the warning
   is usable on most data and keying on it still fails, while on the data driving the failure it is
   barely there. That is what the paper now says.
4. **The online experiment leaked its own future** (see the table above). This was the largest single
   correction: 12.5 points off the headline.

### Scope note (2026-09-04)

The **leakage section was cut from the paper** on the author's decision: four datasets against five,
one against three on its frequency-matched cut, confounded by domain and frequency, and dependent on
an outcome-dependent exclusion. `leakage_axis.py`, its logs and its JSONs remain here. Nothing about
it is retracted; it is out of scope for this paper. Its one surviving contribution to the manuscript
is the contamination disclosure in the Limitations. **Corrected 2026-09-04 against the primary
source** (Chronos, TMLR 10/2024, appendix dataset table): *three* of the four diagnosis datasets
(m4_hourly, m4_daily, m4_weekly) are in Chronos's in-domain benchmark, 1,373 of 1,739 series. The
earlier "two of four" came from `leakage_axis.py`'s agent-verified list, which omitted m4_weekly
entirely; that list is now fixed.

## Files

`<script>_<date>.log` is the captured stdout of each run. `<script>_results.json` (or
`..._results_seed<N>.json`) carries every reported number. `output/` holds the regenerated figures, and four of
them **are** the figures now in the submission (`fig_shift_collapse`, `fig_multimodel`,
`fig_conformal_fix`, `fig_online_multistep`); `fig_leakage.png` is no longer used by the paper.

## How to rerun

```
cd papers/paper3-tsfm-uncertainty/experiments/rerun-2026-09
P=../.venv-p3/bin/python
$P seed_coverage.py            # ~1 min
$P conformal_fix.py            # ~3 min
$P online_multistep.py         # ~10 min
$P online_conformal.py         # ~10 min
$P shift_confound_checks.py    # ~5 min
$P shift_estimator_ceiling.py  # seconds, no model needed
SEED=0 NSAMP=500 $P multimodel_diagnosis.py
SEED=0 NSAMP=500 $P leakage_axis.py     # not used by the paper
```

Use the venv's absolute path. The system `python3` has none of these dependencies.
