# Trustworthy Uncertainty for Frozen Time-Series Foundation Models

*When Does a Frozen Time-Series Foundation Model's Uncertainty Fail, and What Actually Fixes It?*

**Aashan Javed** · Independent Researcher · [ORCID 0009-0005-0820-6243](https://orcid.org/0009-0005-0820-6243)
Preprint: [10.5281/zenodo.21848966](https://doi.org/10.5281/zenodo.21848966)

Open time-series foundation models (TSFMs) are deployed zero-shot with their native quantile
outputs read as calibrated prediction intervals. This repository asks a reliability question
they are not evaluated on: **does that uncertainty stay trustworthy under distribution shift?**
Everything runs on a single Apple-silicon laptop with public GluonTS data at **zero API cost**.

## Headline findings
1. **Diagnosis.** A frozen TSFM's native interval is well-calibrated in-distribution but its
   empirical coverage **collapses under regime shift** (Chronos-Bolt 86%→72% at nominal 80%;
   at a true 90% interval, Chronos-T5 82%→50%), driven by *regime shift, not forecast horizon*.
2. **The collapse is TSFM-wide** and, under shift, a frozen TSFM's interval can be **less
   trustworthy than a seasonal-naive baseline** (50% vs 57% coverage at high shift).
3. **Negative result.** No *static* post-hoc conformal wrapper (global split-CQR,
   locally-normalized CQR, or one keyed on the model's own predicted shift) repairs the
   *conditional* under-coverage; only an oracle grouping by realized shift does, proving the
   failure is fixable miscalibration rather than irreducible difficulty.
4. **Deployable remedy.** *Online* conformal (Adaptive Conformal Inference) substantially
   restores coverage under drift (extreme-drift blocks 48%→65%), with an honest residual gap.
5. **Leakage is not the cause.** Using Chronos's own documented train/zero-shot split,
   pretraining leakage does **not** inflate coverage (unlike accuracy) — so the shift result
   is not a leakage artifact.

This is an honest reliability/evaluation study. It proposes **no new algorithm**.

## Figures
| | |
|---|---|
| `figures/fig_shift_collapse.png` | native coverage vs regime shift and vs lead time |
| `figures/fig_multimodel.png` | collapse is TSFM-wide at true 90%; worse than seasonal-naive |
| `figures/fig_conformal_fix.png` | static conformal cannot repair conditional coverage |
| `figures/fig_online_multistep.png` | online ACI rescues coverage under drift |
| `figures/fig_online_aci.png`, `fig_online_single.png` | online conformal, per-series view |
| `figures/fig_leakage.png` | leakage does not inflate coverage |

## Reproduce
```bash
pip install -r requirements.txt
cd experiments
python seed_coverage.py        # in-distribution calibration baseline
python shift_coverage.py       # diagnosis: coverage collapse under shift
python multimodel_diagnosis.py # collapse is TSFM-wide (true 90%) + seasonal-naive
python conformal_fix.py        # static conformal cannot repair conditional coverage
python online_conformal.py     # online ACI (1-step)
python online_multistep.py     # online ACI (multi-step) rescues drift
python leakage_axis.py         # leakage does not inflate coverage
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
