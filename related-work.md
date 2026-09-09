# Related Work & Novelty Positioning , Paper 3 (verified 2026-07-09)

RETRACTED-VALUE.
**CORRECTED 2026-09-09.** Two claims in this file are retracted. (1) "verified by three parallel
agents" is not verification: the same provenance produced a wrong Chronos dataset list that reached
the paper. (2) The framing below that conformal-under-drift methods "nearly all assume you
train/control the base forecaster" is FALSE for ACI and Conformal-PID and was removed from the paper.
Rows 24 and 26 (Martinez Gil 2604.20122, Wang 2606.18367) were flagged here as must-cite and were
omitted from the submission for eight rounds; both are now cited. All citations below were originally
verified by three parallel agents against arXiv/proceedings primary pages. Flags note anything not fully pinned down , re-check before final cite.

## The gap, in one paragraph
The three literatures we sit between each solve a *piece*, none the whole:
- **Conformal-under-drift** methods are mature (ACI, PID, AgACI, EnbPI/SPCI, weighted /
  beyond-exchangeability, CopulaCPTS, CPTC) , but nearly all assume you *train/control
  the base forecaster*.
- **TSFM calibration** is now being audited (Adler et al. "Beyond Accuracy", ICLR 2026)
  , but **in-distribution only**; shift is explicitly named as future work.
- **TSFM leakage** is raised as a problem (Meyer et al. 2510.13654 is a POSITION paper that
  measures nothing; TSFMAudit 2605.26161 detects contamination but reports accuracy only), and
  **no decontaminated eval splits are released** by either.

**Our wedge (open, narrow, defensible):** *adaptive/conformal coverage of FROZEN TSFM
forecasts, evaluated leakage-honestly AND shift-honestly.* Frame as an empirical
reliability/evaluation bridge + a cheap conformal remedy , NOT a new algorithm.

## Direct prior art , must cite AND differentiate
| Paper | arXiv | What it does | Why it does NOT close our gap |
|---|---|---|---|
| Achour et al. 2025 | 2507.08858 | split-conformal on frozen TSFMs | targets **data-scarcity**, non-adaptive, no shift eval |
| Martinez Gil et al. 2026 | 2604.20122 | adaptive/weighted conformal on frozen TSFM under shift | task is **anomaly detection**, not forecast-interval coverage |
| Adler et al. 2026 (ICLR) "Beyond Accuracy" | 2510.16060 | audits TSFM native calibration (PCE/CCE/SIW), 5 TSFMs | **in-distribution only**; no shift; no leakage control (flags M5 contamination) |
| Wang et al. 2026 | 2606.18367 | coverage under regime shift (90%→~55%) | **traffic-only**, single domain, no leakage control |
| Meyer et al. 2025 | 2510.13654 | **POSITION PAPER.** Names two leakage categories (train-test sample overlap; temporal overlap of correlated series) and argues they risk optimistic estimates. Carries **no** quantitative magnitude. | not an empirical study; no UQ/coverage, no clean splits, no inflation figure to cite |
| TSFMAudit 2026 | 2605.26161 | detects contamination across 6 TSFMs/187 datasets | detection only, no coverage, no clean splits |

## Conformal-for-time-series toolbox (baselines to implement/cite)
- **ACI** , Gibbs & Candès, NeurIPS 2021, 2106.00170 (online, tunable lr).
- **Fully-adaptive ACI** , Gibbs & Candès, JMLR 2024, 2208.08401 (no-tuning target).
- **Conformal PID** , Angelopoulos, Candès, Tibshirani, NeurIPS 2023, 2307.16895 (SOTA online; "scorecaster" can plug in TSFM output).
- **AgACI** , Zaffran et al., ICML 2022, 2202.07282 (parameter-free ACI, AR data).
- **EnbPI** , Xu & Xie, ICML 2021 / TPAMI 2023, 2010.09107 (ensemble, no retrain , fits an expensive frozen model).
- **SPCI** , Xu & Xie, ICML 2023, 2212.03463 (models residual conditional quantile → sharper).
- **Weighted CP** , Tibshirani, Barber, Candès, Ramdas, NeurIPS 2019, 1904.06019 (covariate shift).
- **CP beyond exchangeability** , Barber, Candès, Ramdas, Tibshirani, Ann. Stat. 2023, 2202.13415 (theory license for temporal residuals).
- **CopulaCPTS** , Sun & Yu, ICLR 2024, 2212.03281 (joint multi-horizon coverage).
- **CPTC** , Sun & Yu, NeurIPS 2025, 2509.02844 (change-point conformal , key shift baseline).
- Survey: "Gentle Introduction to Conformal TS Forecasting," 2511.13608.

## The TSFMs (open-weight, frozen, laptop) and their native UQ
| Model | arXiv | UQ mechanism | Native 90% interval? |
|---|---|---|---|
| Chronos | 2403.07815 (TMLR) | sampling categorical token bins | yes (any quantile via samples) |
| **Chronos-Bolt** | AWS blog + HF (no paper) | quantile head, **q∈{0.1..0.9} only** | **no , max 80% natively** ⚠️ |
| Chronos-2 | 2510.15821 | quantile head, **21 quantiles q≈0.01–0.99** | yes (best-calibrated in energy bench) |
| TimesFM-1 | 2310.10688 (ICML 2024) | **point only** | no |
| TimesFM-2.5 | HF (quantile head Mar 2026) | optional quantile head (10th–90th) | ~yes (leads GIFT-Eval) |
| Moirai-1 | 2402.02592 (ICML 2024) | parametric mixture distribution | yes |
| Moirai-2 | 2511.11698 | quantile head (9 quantiles); **severely overconfident (~70%@90%)** | yes |
| Lag-Llama | 2310.08278 | Student-t head (sampling) | yes |
| Sundial | 2502.00816 (ICML 2025 Oral) | generative flow-matching (sampling) | yes |
| Time-MoE | 2409.16040 (ICLR 2025) | **point only** (Huber) | no |

**Implication for model choice:** for true 90% coverage claims use Chronos-2 / Chronos
(sampling) / Sundial / Lag-Llama / Moirai-2. Chronos-Bolt caps at 80% , use it only for
≤80% intervals or wrap it with conformal (which is our contribution anyway).

## Benchmarks / data (all public)
- **GIFT-Eval** , 2410.10393 (ICLR 2025), 23 datasets/7 domains; reports MASE+CRPS but
  **NOT coverage/calibration**, no shift splits; "non-leaking" corpus is pretraining-side only.
- **fev-bench** , 2509.26468 (AutoGluon), 100 tasks, bootstrapped CIs, no coverage/leakage protocol.
- **Monash** , 2105.06643 (NeurIPS 2021 D&B).
- **ProbTS** , 2310.07446 (NeurIPS 2024 D&B), point-vs-distributional across horizons; no leakage/coverage.
- **Long-horizon LTSF**: ETT = **Informer** (Zhou et al., AAAI 2021, 2012.07436);
  electricity/traffic/weather suite = **Autoformer** (Wu et al., NeurIPS 2021, 2106.13008).
  ⚠️ do NOT conflate these two (common citation error).

## Metrics
CRPS / weighted-quantile-loss (dominant), pinball/quantile loss, MSIS (interval score),
empirical coverage (PICP), Winkler; PCE/CCE/SIW are the calibration-decoupled metrics
from Adler et al. 2510.16060. Point: MASE/MAE/RMSE.

## Classical probabilistic baselines
DeepAR (Salinas et al., IJF 2020, 1704.04110); ETS / AutoARIMA / Theta (Gaussian
innovation intervals, via statsforecast/GluonTS); seasonal-naive.

## Flags carried from verification (do not cite blindly)
RETRACTED-VALUE. *(This flag was itself wrong and is corrected 2026-09-09.)*
- Neither the "47%-184% MSE" figure NOR the ">50%" / "~43% MAE" figures are in 2510.13654.
  Re-verified against the arXiv abstract: it is a **position paper** and states no quantitative
  magnitude at all. Do not attribute any inflation number to it. This is the third
  citation-attribution failure in this project's history; the first two are in 01-STATE.
- Chronos-Bolt has no standalone paper , cite AWS blog + HF card.
- ProbFM (2601.10591), energy benchmark (2602.10848), Chiazagomekpere (low-cred venue,
  surrogate forecasters not real TSFMs) , emerging/weak, cite as motivation only.
- Author lists for BasicTS+ / ProbTS not individually verified.
