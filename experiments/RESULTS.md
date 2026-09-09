# Paper 3 , Experimental Results Log

RETRACTED-VALUE. > **2026-09-09: two arms were ADDED that no section below describes** , a localized weighted
> conformal (`conformal_fix.py`) and Barber's fixed-weight nonexchangeable conformal
> (`online_multistep.py`). Neither repairs the collapse. Current Table 1 has seven columns, not five.
> Current online headline: native 59.4, windowed 61.8, nonexchangeable 59.4, ACI 66.6; primary
> contrast ACI minus windowed +4.8 [+2.4,+7.5], Bonferroni [+1.2,+9.4]. Use
> `rerun-2026-09/*_results.json`, never the tables below.

> **READ FIRST (2026-09-04).** Every experiment below has been rerun with a captured log and a
> results JSON in **`rerun-2026-09/`**; read that folder's `README.md` before quoting any number
> here. The four Chronos-Bolt experiments reproduced **exactly**. The two sampling-based ones
> (`multimodel_diagnosis.py`, `leakage_axis.py`) set **no seed**, so the numbers in their sections
> below are a single unseeded draw; they were rerun over three seeds and the paper now reports
> ranges. One claim in the leakage section did not survive reseeding: see that section.

## Seed run , 2026-07-09 (in-distribution native coverage)
**Script:** `seed_coverage.py` · **Model:** Chronos-Bolt-small (48M, frozen, zero-shot,
MPS) · **Data:** GIFT/GluonTS `m4_hourly`, 200 series, H=48 (9,600 forecast points).

| nominal | empirical coverage | gap | MPIW |
|---|---|---|---|
| 80% | 82.1% | +2.1 | 1629.8 |
| 60% | 63.2% | +3.2 | 981.7 |
| 40% | 42.2% | +2.2 | 587.7 |

**Read:** [**PARTLY RETRACTED.** "Well-calibrated" overstates it and the paper no longer says it.
The pooled rerun over 1,739 series puts the native interval *near nominal in aggregate*, with two of
four datasets slightly BELOW nominal; this section rests on one over-covering dataset at n=200.
The numbers themselves are correct and reproduced exactly on 2026-09-04.]
Chronos-Bolt's native quantile intervals are **well-calibrated (slightly
conservative) IN-DISTRIBUTION** on m4_hourly. This is the *expected baseline* and
matches Adler et al. "Beyond Accuracy" (2510.16060): TSFMs are decently calibrated
in-distribution. The paper's story is therefore NOT "native intervals are broken
everywhere" , it's "they sit near nominal in aggregate but fail on the most-shifted series. NOTE: leakage does NOT
inflate coverage (see the leakage run), so leakage is not part of this story."
RETRACTED-VALUE. **[2026-09-04: the leakage section was CUT from the paper. Its measured direction was that in-corpus
datasets cover 2 to 15 points LOWER than held-out, confounded by domain and frequency. The paper now
carries only a contamination disclosure, which states that three of four diagnosis datasets are
in-domain for Chronos.]**
The seed establishes the calibrated baseline the shift experiments must break.

**Methodological catch (fixed):** Chronos-Bolt is trained only on quantiles {0.1..0.9};
requesting 0.05/0.95 is silently clamped to 0.1/0.9 (first run showed identical 90%/80%
rows = artifact). Chronos-Bolt's widest honest interval is **80%**. True 90% coverage
claims require Chronos-2 / sampling-Chronos / Sundial / Lag-Llama / Moirai-2.

## Shift-axis RE-RUN with CIs and per-bin n , 2026-09-03 (SUPERSEDES the 2026-07-09 run below)
**Script:** `shift_coverage_ci.py` · log `shift_coverage_ci_2026-09-03.log` · JSON
`shift_coverage_ci_results.json` · chronos-forecasting **2.3.1** (the 1.x API arg `context`
was renamed `inputs`; the original run's environment no longer existed and was rebuilt).

Why re-run: the paper reported per-bin coverage as bare point estimates with no error bars and
no per-bin n, so the collapse claim could not be checked by a reviewer. There is no training
seed here (the model is frozen and zero-shot), so the real uncertainty is over WHICH series are
evaluated. This run pools more series, reports per-bin n, bootstrap 95% CIs (2,000 resamples of
series within each bin), and a 5-draw subsample check.

Pooled n = **1,739** series (m4_hourly 414, m4_daily 600, tourism_monthly 366, m4_weekly 359).
Per-dataset coverage at nominal 80%: 81.3 / 79.2 / 78.6 / 86.4, so two of four sit slightly below nominal when pooled over ALL shift levels (these are
not a pre-shift measurement; the low-shift figure is bin 1 at 86.0%). The paper previously called the in-distribution baseline
"well-calibrated" on the strength of one over-covering dataset from the smaller n=200 seed run.

| shift bin | n | coverage | 95% CI | norm MPIW |
|---|---|---|---|---|
| 1 (low) | 348 | 86.0% | [83.8, 87.9] | 0.66 |
| 2 | 348 | 82.8% | [80.7, 84.8] | 0.69 |
| 3 | 347 | 82.7% | [80.7, 84.7] | 1.26 |
| 4 | 348 | 82.0% | [79.9, 84.1] | 1.09 |
| 5 (high) | 348 | **71.7%** | [69.1, 74.3] | 1.30 |

**ONE claim is load-bearing: the top quintile. The rest is not.** (Final framing, after two
overcorrections.) The spread across bins 1-4 is **4.0 pts**, which is NOT larger than the lead-time
spread of **4.4 pts** that the paper dismisses as unimportant. So the gentle decline across the lower
bins cannot carry the "shift not horizon" claim, and the paper no longer asks it to. What carries it
is bin 5: 71.7%, 10.3 pts below bin 4, 8.3 pts below nominal, CI [69.1,74.3] entirely below nominal,
against a lead-time worst bin only 1.0 pt below nominal. The lower-bin trend is reported with its
caveats and explicitly marked as not load-bearing.

**Supporting detail (why the trend is not load-bearing).** Tested properly with the stored
per-bin SEs, the lower four bins are NOT flat: bin 1 sits above bins 2/3/4 (p=0.037/0.028/0.0089)
while bins 2, 3 and 4 are mutually indistinguishable (p=0.62 to 0.96), and the weighted trend across
bins 1-4 is -1.23 pts/bin (z=-2.55, p=0.011). Under Bonferroni for the six within-quartet tests
(alpha*=0.0083) no individual pair survives, so the trend is reported WITH that caveat and is explicitly NOT load-bearing; the load-bearing
result is the top bin alone. The top
bin is different in kind: 71.7%, 10.3 pts below bin 4, 8.3 below nominal, the only bin whose CI lies
entirely below nominal. Neither "monotone collapse" (the original) nor "flat then threshold" (my
first correction) is accurate; both were overcorrections in opposite directions. The extreme bins' CIs do not overlap and the high-shift CI lies entirely below
nominal, so the collapse is statistically solid rather than a point-estimate artifact.
Subsample check (5 draws of 300 series): bin 1 86.3 ± 2.8%, bin 5 72.8 ± 4.4%.
Lead-time cut, RE-COMPUTED with the pooled estimator and bootstrap CIs (the earlier version
averaged per-dataset means, which is not comparable to the pooled shift bins):
79.0 [77.1,80.9] / 79.8 [78.0,81.7] / 81.3 [79.4,83.0] / 83.4 [81.7,85.1] / 79.1 [77.1,81.0], n=1739.
CAREFUL: these CIs are NOT all overlapping (lead1 vs lead4 are disjoint, as are lead4 vs lead5) and
three bins DO sit just below nominal (79.0, 79.8, 79.1). Lead time is therefore not inert. What
supports "regime shift, not horizon" is the effect size, not inertness: spread 4.4 pts vs 14.3, and
worst bin 1.0 pt below nominal vs 8.3. Note the two cuts also aggregate differently within a series
(shift bins average coverage over all H steps; lead bins take a single step), which is why the lead
CIs are wider at equal n.

**This reproduces the 2026-07-09 run to within ~0.3 pts on a different chronos version and a
larger, differently drawn pool**, which is a genuine robustness check. The paper now reports
THESE numbers, because this run is reproducible from the archived script and pinned version.
Note the earlier arithmetic slip that the paper carried: 14.8 was the drop between bins, not
the distance below the 80% target (that is 8.5 in the old run, 8.3 here).

## Shift-axis run , 2026-07-09 (SUPERSEDED, RETAINED ONLY FOR PROVENANCE)
RETRACTED-VALUE. > **RETRACTED. Do not quote any number in this section.** It was recomputed on 2026-09-03 (see the
> top of this file). The corrections: the collapse is 86.0 -> 71.7, NOT 86.2 -> 71.5; it is NOT
> monotone (only the top quintile is load-bearing, and the lower-four spread is no wider than the
> lead-time variation); the drop is 14.3 points, and the "14.8" below is an arithmetic slip (it was
> the drop between bins, not the distance below the 80% target, which is 8.3); and the lead-time cut
> is NOT flat.
**Script:** `shift_coverage.py` · Chronos-Bolt-small frozen zero-shot · 1,200 series
across 4 GluonTS datasets (m4_hourly, m4_daily, tourism_monthly, m4_weekly) · native
80% interval. Two real-data cuts, no synthetic perturbation. Figure:
`output/fig_shift_collapse.png`.

**(B) Regime-shift cut** , bin series by scale-free shift `|Δmean|/σ(context)`:
| shift bin | coverage | norm MPIW |
|---|---|---|
| 1 (low) | 86.2% | 0.59 |
| 2 | 84.9% | 0.60 |
| 3 | 84.5% | 1.28 |
| 4 | 83.2% | 1.08 |
| 5 (high) | **71.5%** | 1.45 |

**[RETRACTED] Monotone 14.8-pt coverage collapse (86.2%→71.5%) as real regime shift grows.**
(Superseded: 86.0 -> 71.7, not monotone, 14.3 pts. See the top of this file.)
Mechanism: the native interval DOES widen under shift (MPIW 0.59→1.45) but
**sub-linearly** , it under-compensates, so coverage still falls ~15 pts. Sharper,
more honest story than "it breaks."

**(A) Lead-time cut** , SUPERSEDED by the 2026-09-03 rerun. That rerun shows lead time is NOT
inert (lead1 vs lead4 CIs are disjoint); what supports "shift not horizon" is effect size, 4.4 pts
vs 14.3. **Negative result that matters:** horizon alone does NOT drive miscoverage;
regime shift does. This isolates the cause and motivates a *shift-adaptive* conformal
fix (not merely a wider static interval).

**Methodology fixes vs v1:** robust scale (guards near-constant contexts that made the
shift score explode to 1e9), degenerate series dropped, MPIW normalized per-dataset
before pooling (raw widths not comparable across dataset scales).

**Caveat:** measured on the 80% native interval (Chronos-Bolt's honest max). Confirm the
collapse holds at true 90% with Chronos-2 / sampling models, and that the shift score
isn't merely proxying "harder series" (control: does a conformal interval calibrated
per-shift-bin restore coverage? that's the fix experiment).

## Conformal-fix run , 2026-07-09 (PIVOTAL , reframes the paper)
**Script:** `conformal_fix.py` · Chronos-Bolt-small frozen · 4 datasets, 50/50
cal/test split per dataset, CQR nonconformity (Romano et al. 2019), target 80%.
Figure: `output/fig_conformal_fix.png`. Coverage by realized-shift quintile:

RETRACTED-VALUE. *(The five-column table here is superseded. Two arms were added 2026-09-09, the
observable grouping edges were refit on calibration only, and the width row is now a median
per-series ratio rather than a mean of per-dataset ratios. Current seven-column table below;
`adaptive-CQR (observable)` is now called `shift-keyed`.)*

| shift bin | native | global | normalized | shift-keyed | weighted | persistence | oracle |
|---|---|---|---|---|---|---|---|
| 1 (low) | 88.0 | 84.7 | 85.9 | 83.9 | 85.1 | 85.8 | 84.8 |
| 5 (high) | **71.4** | 71.6 | 70.3 | 72.1 | 72.4 | 71.3 | **79.9** |
| overall | 82.0 | 80.4 | 80.5 | 80.0 | 80.6 | 80.1 | 79.6 |
| width × (median per-series) | 1.00 | 0.99 | 0.97 | 0.99 | 0.98 | 0.99 | 0.97 |

**Finding (honest, and stronger than "conformal fixes it"):**
1. The collapse is **fixable calibration, not irreducible difficulty** , the oracle
   Mondrian conformal (given the realized shift label) restores the high-shift bin
   71%→80%. Proof of fixability.
2. **No FIXED-RULE post-hoc conformal repairs conditional coverage under shift:**
   global split-CQR, locally-normalized CQR, shift-keyed CQR on the model's OWN
   predicted shift, a localized weighted conformal, and a persistence-keyed scheme
   running no model all leave the high-shift bin at 70.3-72.4%. Note the sign of the
   other bins: native OVER-covers there (88.0/84.0/82.9/82.7 against 80), so these
   arms lowering them is movement toward nominal, not loss. The real bound is on
   capability: per-dataset deficits run 4.7 to 20.5 points and the best fixed-rule
   arm delivers about 3.
RETRACTED-VALUE. 3. **Why: [RETRACTED 2026-09-08, this explanation is wrong.]** This section claimed the model
   cannot see the shift coming. Measured against an information-free persistence null
   (`rerun-2026-09/conformal_fix.py`), the model's predicted shift beats the null by +0.55, +0.53 and
   +0.20 on three of four datasets, and by only +0.02 on m4_daily, the dataset that dominates the
   collapse. So the warning is present and usable on most data, and keying on it still fails; it is
   absent only where the failure is worst. The paper now says that.

**Reframed thesis:** for the two Chronos variants tested (shared backbone, so not a TSFM-class
statement), native interval collapse under unanticipated regime shift is
real and fixable-in-principle, but **static post-hoc conformal is not the fix** , the
deployable remedy must be *sequential/online* (ACI / Conformal-PID), which reacts to
observed miscoverage over a data stream rather than trusting the model's own outputs.
This turns the paper from "add conformal" into a sharper diagnosis + negative-result +
online-remedy arc.

**Decisive next experiment:** online conformal on LONG series with genuine regime
changes , rolling one-step forecasts, ACI updates α from realized coverage, show it
recovers coverage under drift where native + static conformal fail. (Cross-sectional
one-shot setup here deliberately excludes online adaptation; the sequential setup is
where the positive deployable fix lives , matches ACI/PID lit: 2106.00170, 2307.16895.)
RETRACTED-VALUE. **[This forward-looking guess was WRONG, 2026-09-08. The sequential setup does not house a
"deployable fix": online conformal redistributes coverage from calm to drifted regimes and still
falls short of target.]**

## Online-ACI run , 2026-07-09 (Act 3. **HEADING RETRACTED: it is not "the deployable fix"**; see the multi-step correction below. Online conformal redistributes coverage rather than adding it.)
**Script:** `online_conformal.py` · Chronos-Bolt-small frozen, rolling 1-step-ahead over
100 non-stationary series (40 exchange_rate financial-drift + 60 m4_hourly), warmup=100
eval=150 window=100 γ=0.03, target 80%. Figures: `output/fig_online_aci.png` (pooled
rolling coverage), `output/fig_online_single.png` (single drifting exchange series).
Metric: local-dev = mean |rolling(30) coverage − 80%| per series (conditional validity).

| method | marginal cov | local-dev ↓ | width |
|---|---|---|---|
| native | 88.6% | 11.1 | 1.00× |
| static-split | 81.5% | 9.6 | 0.60× |
| windowed-CQR | 80.8% | 8.0 | 0.59× |
| **ACI (online)** | **80.1%** | **6.4** | 0.61× |

RETRACTED-VALUE. **Finding [SUPERSEDED 2026-09-08]:** this called ACI "the deployable fix static conformal is not".
On the corrected multi-step experiment ACI gains +7.2 pts [+2.2,+12.3] in the most-drifted bin but
**loses** 4.5 and 2.8 points in the calm bins and ends below native marginally: it moves coverage,
it does not add it. Original text follows. Monotone ablation , static fixes only the marginal rate (local-dev
9.6), trailing-window adapts to scale (8.0), full online α-adaptation gives best
conditional validity (6.4) , at correct marginal coverage (80.1%) and **40% narrower**
intervals than the over-conservative native output.

**Honest nuances (write these in):**
- At 1-step, native OVER-covers (88.6%, 40% too wide) , opposite of the multi-step
  UNDER-coverage in Act 1. So native intervals are miscalibrated in BOTH directions
  depending on horizon/regime; ACI corrects both (right coverage, adaptive width).
- ACI's advantage here is real but modest (local-dev 6.4 vs 9.6) because 1-step on
  these series is a mild stress. STRENGTHENING TODO: rerun online at multi-step horizon
  so native under-covers under drift and ACI visibly rescues it , closes the loop with
  Act 1 directly (removes the 1-step-vs-multi-step horizon mismatch a reviewer would flag).

## Online-ACI MULTI-STEP run , 2026-07-09 (SUPERSEDED 2026-09-04, RETAINED FOR PROVENANCE)
> **RETRACTED. Do not quote any number in this section.** This run stratified origins by
> `|dmean| / std(last 20 points)` with a 1e-8 floor, not by the paper's defined score
> `|dmean| / sigma(context)`, even though the figure axis carried the paper's notation. Rerun on the
> paper's own score, AND with a lookahead removed. The original setup advanced origins by 1 step with
> H=12, so the calibration buffer held the previous block, sharing 11 of its 12 values with the
> current target. **Leak-free (all feedback lagged by H):** native **59.4%**, static-split 58.3%,
> windowed-CQR **61.8%**, ACI **66.6%** against an 80% target. Unlagged the same arms read 69.0% and
> **79.2%**, so the lookahead alone was worth 12.5 points. Paired, stream-clustered bootstrap over
> the 55 contributing underlying series: ACI **+7.2 pts [+2.2, +12.3]** vs native in the extreme bin (excludes
> zero), windowed-CQR +2.4 [-1.9, +6.9] (does not). ACI also **loses** 4.5 and 2.8 points in the two
> calmest bins, so it redistributes coverage rather than adding it. This section's "deployable fix"
> conclusion is retracted.

**Script:** `online_multistep.py` · frozen Chronos-Bolt, rolling H=12 blocks over 100
drifting series, γ=0.05, target 80%. Figure: `output/fig_online_multistep.png`.
Coverage stratified by per-origin realized drift (mirrors Act-1's x-axis):

| method | marginal | low | mid | high | extreme drift | width |
|---|---|---|---|---|---|---|
| native | 80.1% | 83.0 | 80.9 | 79.6 | **47.8%** | 1.00× |
| static-split | 77.5% | 78.6 | 78.6 | 80.8 | 51.4% | 0.71× |
| **ACI** | 80.1% | 81.1 | 81.3 | 79.8 | **64.5%** | 1.00× |

**Finding (honest, credible):** at the SAME multi-step horizon where Act-1 found the
RETRACTED-VALUE.
collapse, native crashes to **47.8%** coverage in extreme-drift blocks. **Online ACI
recovers it to 64.5% (+17 pts)** while holding ~80% elsewhere and correct marginal ,
but does NOT fully restore 80% under extreme abrupt drift. Honest limitation: ACI adapts
with a ~1/γ-origin lag and cannot pre-empt a shift inside a single forecast block. This
motivates richer online methods (Conformal-PID scorecaster 2307.16895; CPTC 2509.02844)
as future work , a genuine open-problem ending, not an overclaim. Removes the
1-step-vs-multi-step horizon mismatch: the online fix now rescues the exact failure
diagnosed in Act 1.

## Model-breadth run , 2026-07-09 (SUPERSEDED 2026-09-04: sample budget too small)
> **Numbers below are from an unseeded N=50 run whose estimator cannot reach 90%.** At N=500 the
> figures are overall **71.7-72.1%**, low-shift 85.3-85.5, high-shift 52.1-53.1 (`*_n500.json`).
> Also note "both models share the T5 backbone and corpus" is not established: Chronos-Bolt's corpus
> composition is unpublished.

**Script:** `multimodel_diagnosis.py` · 3 datasets (m4_hourly, tourism_monthly,
m4_weekly), 100 series each, TRUE 90% interval. Figure: `output/fig_multimodel.png`.
Coverage by shift quintile (nominal 90%):

| model (frozen, zero-shot) | overall | low shift | high shift | collapse |
|---|---|---|---|---|
RETRACTED-VALUE. *(N=50 budget, superseded; at N=500 the row is 71.7-72.1 / 85.4 / 52.1.)*
| Chronos-T5-small (sampling, 50 draws) | 69.3% | 82% | **50%** | 32 pts |
| seasonal-naive (classical baseline) | 75.1% | 82% | 57% | 24 pts |

**Findings:**
1. **The collapse is not a Chronos-Bolt quirk** , a different decoding head on the same backbone (Chronos-T5,
   sampling-based) collapses too, and harder at true 90% (82%→50%).
2. **At true 90%, sampling-Chronos is badly overconfident even overall** (69% vs 90%),
   worse than Chronos-Bolt's mild in-distribution conservatism at 80% , i.e. the
   miscalibration is level- and model-dependent.
3. **At HIGH shift the frozen model covers less often than seasonal-naive** (50% vs 57%). At low
   shift they are equal (82% vs 82%), so this is a high-shift statement, not an every-level one.
   It answers "is the frozen interval even better than naive?" with, for coverage at high shift,
   **no** (on coverage alone; we do not compare widths). (Robust to sample count: 20 draws
   gave 67% overall, 50 draws 69% , more draws widen extreme quantiles, so this is not a
   sampling-resolution artifact.)

RETRACTED-VALUE. > **2026-09-04, at the SUPERSEDED N=50 budget:** overall 68.5-69.1%, low-shift 82-84%, high-shift
> 48-50%. **At the corrected N=500 budget the paper reports overall 71.7-72.1%, low-shift 85.3-85.5,
> high-shift 52.1-53.1.** seasonal-naive is deterministic and identical every seed (75.1 / 82 / 57). The finding is
> robust. **Separately, this experiment's figure was titled "Coverage collapse under shift is
> TSFM-wide", a claim the paper retracts; the title has been corrected.**

**Toolchain note:** Chronos-2 and Moirai-2 (different-vendor breadth) require Python
≥3.10; this env is 3.9, so both installs no-op'd. **[SUPERSEDED: the env is now Python 3.13 and
Chronos-2 DOES load. It is disabled by default in the rerun (`WITH_CHRONOS2=1` to opt in) so the
rerun reproduces the published experiment. Enabling it is an open decision, not a default.]** Adding them is a clean follow-up on a
3.10+ env , would be the first genuinely independent pretraining run and is what a real
"TSFM-wide" claim would need; it would also add a true
quantile-head 90% model.

## Full 3-act arc now complete (all laptop / public / $0 API)
1. **Diagnosis** (`shift_coverage_ci.py`) , native 80% interval collapses 86%→72% under
   real regime shift. Lead time is NOT inert (its best and worst bins have disjoint CIs), but its
spread is 4.4 pts against the shift cut's 14.3 and its worst bin is 1.0 pt below nominal against
8.3, so shift rather than lead time is the dominant driver.
2. **Negative result + control** (`conformal_fix.py`) , no *static* post-hoc conformal
   (global / normalized / self-adaptive) repairs conditional coverage; oracle proves
   it's fixable calibration, not difficulty.
3. **Deployable remedy** (`online_conformal.py`) , *online* ACI gives the best marginal +
   conditional coverage of the schemes tried, at 39% narrower width than native in the ONE-STEP run.
   RETRACTED-VALUE. **[CORRECTED 2026-09-08:** on the paper's own shift score AND with feedback lagged by H to remove
   a lookahead, ACI reaches **66.6%** against an 80% target, not 64.5% and not the 79.2% the unlagged
   run reports. It gains +7.2 pts [+2.2,+12.3] in the extreme bin but loses 4.5 and 2.8 in the calm
   bins: redistribution, not repair.**]**

## Leakage-axis run , 2026-07-09 (honest: leakage does NOT inflate coverage)
**Script:** `leakage_axis.py` · frozen Chronos-T5-small (sampling, true 90%). Leakage
ground truth = Chronos paper Table 3 (arXiv:2403.07815, verified): Benchmark I in-domain
(IN training = "leaking") vs Benchmark II zero-shot (held out = "non-leaking"). Model is
Chronos-T5 because the split is documented for T5, not Bolt. Figure: `output/fig_leakage.png`.

| cut | leaking cov | non-leaking cov | Δ |
|---|---|---|---|
| all series | 69.6% | 72.0% | −2.4 |
| low-shift (shift-controlled) | 71.9% | 78.9% | −7.0 |
| hourly-only, low-shift (freq-matched) | 69.6% | 82.9% | −13.3 |

**Findings (honest):**
RETRACTED-VALUE. > **CORRECTION, superseded twice. Current as of 2026-09-08.** This run was unseeded at N=20, a
> budget whose estimator cannot reach 90%. At the corrected **N=500** budget across three seeds:
> all-series -2.26 / -2.18 / -2.61, low-shift -8.90 / -8.74 / -8.92, frequency-matched -14.80 /
> -14.86 / -15.37. All three cuts are stable in sign; the earlier "flips sign, +1.5" was N=20
> estimator noise. **The leakage section was CUT from the paper on 2026-09-04.** Its only surviving
> use is the contamination disclosure in the Limitations, which cites both the -2 (four datasets vs
> five) and -15 (one held-out dataset, n=18, after two outcome-dependent exclusions) ends.

1. **Leakage does NOT inflate coverage.** Across all three cuts, "leaking" (in-training)
   datasets have equal-or-LOWER coverage than held-out ones , the opposite of the
   accuracy inflation leakage is documented to cause. Both groups sit far below the 90%
   nominal line (overconfident), consistent with the shift/breadth results.
2. **The cross-dataset comparison is inherently confounded.** The documented
   leakage→accuracy effect does not cleanly reproduce here either (leaking sMAE 0.158 ≈
   non-leaking 0.149) , because dataset-level leaking/non-leaking labels conflate leakage
   with domain/frequency/intermittency. (Intermittent car_parts gave 0% coverage , a model
   failure, not leakage , and was excluded; taxi_30min was a volatility outlier, excluded.)
3. **Implication:** leakage does not INFLATE coverage here (all three cuts favour the held-out
   group, by 2.4 / 7.0 / 13.3 pts). We do NOT claim coverage is less leakage-sensitive than
   accuracy: the documented accuracy effect did not cleanly reproduce in our data either
   (0.158 vs 0.149), so the two sensitivities cannot be ranked on this evidence. What follows is
   narrower and sufficient: the shift-collapse result is not a leakage artifact. A definitive leakage-controlled coverage benchmark needs SAME-SERIES
   temporal post-cutoff splits, which public benchmarks don't release [Meyer et al. 2510.13654]
   , an open infrastructure gap. For the two Chronos variants tested (which share a backbone, so this is not a TSFM-class
   statement), the dominant reliability threat is
   distribution shift, not leakage.

**Caveat:** non-leaking hourly = traffic only (n=18 low-shift), so the freq-matched cut is
a single non-leaking dataset; treat as indicative. Several Monash datasets failed to
auto-download (transient DNS); used reliable Benchmark-I/II subsets.

## Paper artifacts written , 2026-07-09
- `revisions/paper3-workshop.tex` , workshop-length paper (Overleaf-ready; local tectonic
  compile blocked by sandbox network, compiles on Overleaf like Paper 2). All sections
  done except the leakage subsection (awaiting `leakage_axis.py` on the verified split).
- `revisions/references.bib` , 27 verified citations.
- `revisions/*.png` , 5 figures staged next to the tex.
- `experiments/leakage_axis.py` , leakage harness (shift-controlled, accuracy sanity check),
  awaiting verified LEAKING/NON-LEAKING dataset lists from Chronos's documented train/zero-shot split.

## Next experiments (planned)
1. **Shift axis (headline):** same model, calibrated-vs-shifted split , pick a dataset
   with a regime change (or hold out a drifted segment) and show coverage drop.
2. **Model axis:** add Chronos-2 (true 90%), Moirai-2 (reported ~70%@90% , reproduce the
   overconfidence), Sundial, + seasonal-naive/ARIMA baselines.
3. **Leakage axis:** leaking vs non-leaking split (GIFT-Eval pretrain corpus / post-cutoff).
4. **Fix:** split-conformal + ACI/EnbPI on frozen residuals → recovered coverage + MPIW cost.
