# Trustworthy Uncertainty for Frozen Time-Series Foundation Models

*When Does a Frozen Time-Series Foundation Model's Uncertainty Fail, and What Actually Fixes It?*

**Aashan Javed** · Independent Researcher · [ORCID 0009-0005-0820-6243](https://orcid.org/0009-0005-0820-6243)
Preprint: [10.5281/zenodo.21848966](https://doi.org/10.5281/zenodo.21848966)

Open time-series foundation models (TSFMs) are deployed zero-shot with their native quantile
outputs read as calibrated prediction intervals. This repository asks a reliability question
they are not evaluated on: **does that uncertainty stay trustworthy under distribution shift?**
Everything runs on a single Apple-silicon laptop with public GluonTS data at **zero API cost**.

> **Corrected September 2026.** Several headline claims below were revised after a rerun with
> confidence intervals and per-bin sample sizes. See [`CORRECTION.md`](CORRECTION.md) for the full
> list. The corrected findings are stated here; `experiments/RESULTS.md` marks every superseded run.

## Headline findings
1. **Diagnosis.** Frozen Chronos-Bolt's native interval sits near nominal in aggregate (81.1% at a
   nominal 80%, though two of four datasets fall slightly below it) and then **fails on the
   most-shifted fifth of series**: coverage drops to 71.7%, 8.3 points below target, with a
   bootstrap CI entirely below nominal. Across the lower four shift quintiles the spread (4.0 pts)
   is no wider than the lead-time variation (4.4 pts), so only the top quintile is load-bearing.
   A lead-time cut spans 79.0-83.4% and its worst bin is 1.0 point below nominal, so the failure
   tracks *regime shift rather than forecast horizon* by effect size, not because lead time is inert.
2. **The collapse holds for a second Chronos variant** at a true 90% interval (82%→50%), where it
   also covers less often than seasonal-naive (50% vs 57% at high shift, on coverage alone).
   Chronos-Bolt and Chronos-T5 share the T5 backbone and pretraining corpus, so this is evidence
   **within one model family and not a claim about TSFMs as a class**.
3. **Negative result.** No *static* post-hoc conformal wrapper (global split-CQR,
   locally-normalized CQR, or one keyed on the model's own predicted shift) repairs the
   *conditional* under-coverage; only an oracle grouping by realized shift does, which indicates
   on a single run that the failure is fixable miscalibration rather than irreducible difficulty.
4. **Deployable remedy.** *Online* conformal (Adaptive Conformal Inference) substantially
   restores coverage under drift (extreme-drift blocks 48%→65%), with an honest residual gap.
5. **No evidence that leakage explains it.** Using Chronos's own documented train/zero-shot split,
   leakage does **not inflate** coverage on any of three cuts. We do not claim a null: the gaps are
   -2.4, -7.0 and -13.3 points, the comparison is confounded by domain and frequency, and the
   documented accuracy effect did not reproduce here either. This is an absence of evidence, not a
   demonstration of absence.

This is an honest reliability/evaluation study. It proposes **no new algorithm**.

## Figures
| | |
|---|---|
| `figures/fig_shift_collapse.png` | native coverage vs regime shift and vs lead time |
| `figures/fig_multimodel.png` | the failure holds for a second Chronos variant at true 90%; covers less often than seasonal-naive |
| `figures/fig_conformal_fix.png` | static conformal cannot repair conditional coverage |
| `figures/fig_online_multistep.png` | online ACI rescues coverage under drift |
| `figures/fig_online_aci.png`, `fig_online_single.png` | online conformal, per-series view |
| `figures/fig_leakage.png` | leakage does not inflate coverage (three cuts, all same sign) |

## Reproduce
```bash
pip install -r requirements.txt
cd experiments
python seed_coverage.py        # in-distribution calibration baseline
python shift_coverage_ci.py    # diagnosis (CURRENT): per-bin n, bootstrap CIs, trend test
python shift_coverage.py       # superseded 2026-07 version, kept for provenance
python multimodel_diagnosis.py # second Chronos variant at true 90% + seasonal-naive
python conformal_fix.py        # static conformal cannot repair conditional coverage
python online_conformal.py     # online ACI (1-step)
python online_multistep.py     # online ACI (multi-step) rescues drift
python leakage_axis.py         # no evidence leakage inflates coverage
```
Models are open-weight (Amazon Chronos family) and run frozen/zero-shot on Apple MPS. Data
downloads automatically via GluonTS. Full numbers and method notes: [`experiments/RESULTS.md`](experiments/RESULTS.md).
Verified related work: [`related-work.md`](related-work.md).

## Cite
```bibtex
@misc{javed2026tsfm,
  author = {Javed, Aashan},
  title  = {When Does a Frozen Time-Series Foundation Model's Uncertainty Fail, and What Actually Fixes It?},
  year   = {2026},
  doi    = {10.5281/zenodo.21848966},
  note   = {Independent Researcher}
}
```

## License
Code: MIT (see `LICENSE`). Paper PDF: CC BY 4.0.
