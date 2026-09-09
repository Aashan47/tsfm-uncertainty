"""
Conformal-fix experiment (Paper 3, prescriptive result + the key control).

Question: the frozen TSFM's native 80% interval collapses to ~72% under regime shift
(see shift_coverage.py). Is that (a) irreducible difficulty, or (b) fixable
miscalibration? And does a *deployable* conformal wrapper restore coverage?

Setup: pool series across 4 GluonTS datasets; per dataset split 50/50 into
CALIBRATION and TEST (even/odd index -> no RNG). Nonconformity = CQR score
    e = max(lo - y, y - hi)   (Romano, Patterson, Candes 2019), per (series, step).
Finite-sample quantile level: ceil((1-a)(n+1))/n with a=0.2 (matches native 80%).

Methods (all wrap the SAME frozen forecasts; conformal is per-dataset so scales don't mix):
  1. native            — [lo, hi] as the model emits it (baseline; collapses).
  2. global-CQR        — [lo-Q, hi+Q], Q = pooled cal-quantile (restores MARGINAL cov only).
  3. normalized-CQR    — [lo-Q*w, hi+Q*w], w = native width (DEPLOYABLE, uses no future info;
                          widens more where the model is already unsure).
  4. mondrian-CQR      — separate Q per realized-shift quintile (ORACLE control: uses the
                          future to group; proves the failure is calibration, not difficulty).

Report coverage per realized-shift quintile (same x-axis as Fig 1) + width cost.
Laptop/MPS, public data, $0 API.
"""
import os, math, json, warnings
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gluonts.dataset.repository import get_dataset
from chronos import BaseChronosPipeline

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "amazon/chronos-bolt-small"
DATASETS = ["m4_hourly", "m4_daily", "tourism_monthly", "m4_weekly"]
MAX_SERIES = 300
ALPHA, LO, HI = 0.20, 0.10, 0.90     # native 80% interval
N_BINS = 5
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def conformal_Q(scores, alpha):
    """Split-conformal finite-sample quantile of nonconformity scores."""
    n = len(scores)
    if n == 0:
        return 0.0
    k = math.ceil((1 - alpha) * (n + 1)) / n
    k = min(max(k, 0.0), 1.0)
    return float(np.quantile(scores, k, method="higher"))


def weighted_conformal_Q(scores, weights, alpha):
    """Weighted split-conformal quantile (Tibshirani et al. 2019, Barber et al. 2023).

    Normalises the calibration weights against a unit point mass for the test point, which sits at
    +inf, and returns the (1-alpha) quantile of the resulting weighted distribution. Returning inf
    means the weighted mass below the test atom never reaches 1-alpha, i.e. the interval is
    uninformative for that point; we count that as covered and record the width as NaN.
    """
    if len(scores) == 0:
        return float("inf")
    order = np.argsort(scores)
    s = scores[order]
    w = np.asarray(weights, dtype=float)[order]
    total = w.sum() + 1.0                      # +1 = the test point's own normalised weight
    cum = np.cumsum(w) / total
    idx = int(np.searchsorted(cum, 1.0 - alpha, side="left"))
    return float(s[idx]) if idx < len(s) else float("inf")


def predict_dataset(pipe, name):
    ds = get_dataset(name)
    H = ds.metadata.prediction_length
    ctxs, tgts, shifts, tailm, scales, lastv = [], [], [], [], [], []
    for i, s in enumerate(ds.test):
        if i >= MAX_SERIES:
            break
        y = np.asarray(s["target"], dtype=np.float32); y = y[np.isfinite(y)]
        if len(y) <= 2 * H + 10:
            continue
        ctx, tgt = y[:-H], y[-H:]
        tail = ctx[-max(H, 20):]
        scale = max(np.std(ctx), 0.01 * (abs(np.mean(ctx)) + 1e-6))
        if np.std(ctx) < 1e-6 * (abs(np.mean(ctx)) + 1e-6):
            continue
        shifts.append(abs(float(np.mean(tgt)) - float(np.mean(tail))) / scale)
        ctxs.append(torch.tensor(ctx)); tgts.append(tgt)
        tailm.append(float(np.mean(tail))); scales.append(scale)
        lastv.append(float(ctx[-1]))
    if not ctxs:
        return None
    q, _ = pipe.predict_quantiles(inputs=ctxs, prediction_length=H, quantile_levels=[LO, 0.5, HI])
    q = q.cpu().numpy()
    med = q[:, :, 1]
    # OBSERVABLE shift estimate: model's own predicted level change vs context (no future info)
    shift_hat = np.abs(med.mean(axis=1) - np.array(tailm)) / np.array(scales)
    # information-free null: a persistence "forecast" that cannot know the target at all.
    shift_null = np.abs(np.array(lastv) - np.array(tailm)) / np.array(scales)
    return dict(lo=q[:, :, 0], hi=q[:, :, 2], tgt=np.stack(tgts),
               shift=np.array(shifts), shift_hat=shift_hat, shift_null=shift_null,
               H=H, name=name)


def cov_width(lo, hi, tgt):
    inside = (tgt >= lo) & (tgt <= hi)
    return inside.mean(), (hi - lo).mean()


def main():
    print(f"device={DEVICE}  model={MODEL}  native {1-ALPHA:.0%} interval\n")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)
    packs = [p for p in (predict_dataset(pipe, n) for n in DATASETS) if p]

    # global shift-bin edges (realized shift), for eval + mondrian groups
    allshift = np.concatenate([p["shift"] for p in packs])
    edges = np.quantile(allshift, np.linspace(0, 1, N_BINS + 1)); edges[-1] += 1e-9

    # observable predicted-shift bin edges (from model's own forecast; deployable)
    allshat = np.concatenate([p["shift_hat"] for p in packs])
    from scipy.stats import spearmanr
    allnull = np.concatenate([p["shift_null"] for p in packs])
    _rho, _p = spearmanr(allshift, allshat)
    _rn, _pn = spearmanr(allshift, allnull)
    print(f"\nMECHANISM TEST, with an information-free control:")
    print(f"  {'dataset':18} {'model rho':>10} {'persistence-null rho':>22} {'gain':>8}")
    percap = {}
    for pk in packs:
        r1 = spearmanr(pk['shift'], pk['shift_hat']).statistic
        r0 = spearmanr(pk['shift'], pk['shift_null']).statistic
        percap[pk['name']] = {"model_rho": float(r1), "null_rho": float(r0),
                              "gain": float(r1 - r0), "n": int(len(pk['shift']))}
        print(f"  {pk['name']:18} {r1:+10.3f} {r0:+22.3f} {r1-r0:+8.3f}")
    print(f"  {'POOLED':18} {_rho:+10.3f} {_rn:+22.3f} {_rho-_rn:+8.3f}")
    # Fit on the CALIBRATION halves only. These edges define a deployable grouping, so fitting them
    # on the test half would be exactly the kind of lookahead Section 4 rules out; the bandwidth
    # beside them was already cal-only. The evaluation edges for the realized shift (`edges`) are a
    # reporting stratification, not part of any arm, and stay on the full pool as in Section 2.
    cal_shat = np.concatenate([p["shift_hat"][np.arange(len(p["shift"])) % 2 == 0] for p in packs])
    hedges = np.quantile(cal_shat, np.linspace(0, 1, N_BINS + 1))
    hedges[0] = -np.inf; hedges[-1] = np.inf
    # The mechanism test above shows the persistence proxy carries almost all of the model's
    # warning. It uses only the context (last value vs tail mean), so it is deployable in exactly
    # the same sense as shift_hat. A negative result over model-keyed wrappers is incomplete
    # without it, so it is a sixth arm rather than a footnote.
    cal_null = np.concatenate([p["shift_null"][np.arange(len(p["shift"])) % 2 == 0] for p in packs])
    nedges = np.quantile(cal_null, np.linspace(0, 1, N_BINS + 1))
    nedges[0] = -np.inf; nedges[-1] = np.inf

    METHODS = ["native", "global-CQR", "normalized-CQR", "shift-keyed CQR (obs.)",
               "weighted-CQR (obs., localized)", "persistence-keyed CQR (obs.)",
               "mondrian-CQR (oracle)"]
    # accumulate per-method, per-bin: list of per-series coverage; and width ratio vs native
    bin_cov = {m: [[] for _ in range(N_BINS)] for m in METHODS}
    bin_ds  = {m: [[] for _ in range(N_BINS)] for m in METHODS}   # dataset label per entry above
    tot_cov = {m: [] for m in METHODS}
    # Width relative to native. Three summaries are wrong here and all three were tried: an
    # arithmetic mean of per-dataset ratios (equal weight to datasets whose widths differ by orders
    # of magnitude), a ratio of pooled raw widths (dominated by m4_hourly's scale alone), and any
    # arithmetic mean of ratios at all. We keep the SERIES-level ratio distribution and report its
    # median, plus the per-dataset pooled ratio for each dataset, so no scale is silently weighted.
    ser_wr = {m: [] for m in METHODS}                 # per-test-series width / that series' native
    bin_wr = {m: [[] for _ in range(N_BINS)] for m in METHODS}   # same, split by evaluation bin
    ds_w_sum = {m: {} for m in METHODS}               # per-dataset summed width

    inf_rows = {}
    ess_rows = {}
    BAND_MULTS = [0.5, 1.0, 2.0]      # i.e. 0.25 sigma, 0.5 sigma (reported), 1.0 sigma
    band_sens = {}
    for p in packs:
        lo, hi, tgt, shift = p["lo"], p["hi"], p["tgt"], p["shift"]
        n = len(shift)
        idx = np.arange(n)
        cal, tst = idx[idx % 2 == 0], idx[idx % 2 == 1]
        w = np.maximum(hi - lo, 1e-6)                       # native width (observable)
        e = np.maximum(lo - tgt, tgt - hi)                  # CQR score [n,H]
        sbin = np.clip(np.digitize(shift, edges[1:-1]), 0, N_BINS - 1)

        hbin = np.clip(np.digitize(p["shift_hat"], hedges[1:-1]), 0, N_BINS - 1)  # observable
        Qg = conformal_Q(e[cal].ravel(), ALPHA)
        Qn = conformal_Q((e[cal] / w[cal]).ravel(), ALPHA)
        Qm = {b: conformal_Q(e[cal][sbin[cal] == b].ravel(), ALPHA) for b in range(N_BINS)}
        Qa = {b: conformal_Q(e[cal][hbin[cal] == b].ravel(), ALPHA) for b in range(N_BINS)}
        nbin = np.clip(np.digitize(p["shift_null"], nedges[1:-1]), 0, N_BINS - 1)   # observable
        Qp = {b: conformal_Q(e[cal][nbin[cal] == b].ravel(), ALPHA) for b in range(N_BINS)}

        # WEIGHTED conformal (Tibshirani et al. 2019 / Barber et al. 2023), deployable form.
        # For each test series we reweight the calibration scores by a Gaussian kernel on the
        # distance between its OBSERVABLE predicted shift and each calibration series' predicted
        # shift, then take the weighted conformal quantile. This is the continuous generalisation of
        # the shift-keyed grouping and needs no density ratio and no future information.
        shat = p["shift_hat"]
        band = 0.5 * float(np.std(shat[cal])) + 1e-9
        cal_scores = e[cal].ravel()
        cal_owner = np.repeat(np.arange(len(cal)), e.shape[1])   # which cal series each score is from
        Qw_by_row = {}
        for r in tst:
            d = (shat[cal] - shat[r]) / band
            wser = np.exp(-0.5 * d * d)
            Qw_by_row[r] = weighted_conformal_Q(cal_scores, wser[cal_owner], ALPHA)
            if not np.isfinite(Qw_by_row[r]):
                inf_rows.setdefault(p["name"], []).append(int(r))
            # Kolmogorov ESS of the SERIES-level weights. The fallback can hardly fire when
            # thousands of scores are summed against one test atom, so the honest diagnostic is
            # how many calibration series the kernel actually leans on, not whether it fired.
            ess_rows.setdefault(p["name"], []).append(
                float(wser.sum() ** 2 / max(float((wser ** 2).sum()), 1e-12)))
        # Bandwidth sensitivity: one bandwidth is not a test of the weighted family.
        for mult in BAND_MULTS:
            if abs(mult - 1.0) < 1e-12:
                continue
            bm = mult * 0.5 * float(np.std(shat[cal])) + 1e-9
            qq = {}
            for r in tst:
                d2 = (shat[cal] - shat[r]) / bm
                w2 = np.exp(-0.5 * d2 * d2)
                qq[r] = weighted_conformal_Q(cal_scores, w2[cal_owner], ALPHA)
            L2 = lo[tst] - np.array([qq[r] for r in tst])[:, None]
            H2 = hi[tst] + np.array([qq[r] for r in tst])[:, None]
            cv2 = ((tgt[tst] >= L2) & (tgt[tst] <= H2)).mean(axis=1)
            band_sens.setdefault(mult, {"cov": [], "bin": []})
            band_sens[mult]["cov"].append(cv2)
            band_sens[mult]["bin"].append(sbin[tst])

        def intervals(method, rows):
            if method == "native":      return lo[rows], hi[rows]
            if method == "global-CQR":  return lo[rows] - Qg, hi[rows] + Qg
            if method == "normalized-CQR": return lo[rows] - Qn * w[rows], hi[rows] + Qn * w[rows]
            if method == "shift-keyed CQR (obs.)":
                q = np.array([Qa[b] for b in hbin[rows]])[:, None]   # observable shift groups
                return lo[rows] - q, hi[rows] + q
            if method == "weighted-CQR (obs., localized)":
                q = np.array([Qw_by_row[r] for r in rows])[:, None]
                return lo[rows] - q, hi[rows] + q
            if method == "persistence-keyed CQR (obs.)":
                q = np.array([Qp[b] for b in nbin[rows]])[:, None]
                return lo[rows] - q, hi[rows] + q
            if method == "mondrian-CQR (oracle)":
                q = np.array([Qm[b] for b in sbin[rows]])[:, None]   # oracle realized-shift groups
                return lo[rows] - q, hi[rows] + q

        for m in METHODS:
            L, Hh = intervals(m, tst)
            per_series_cov = ((tgt[tst] >= L) & (tgt[tst] <= Hh)).mean(axis=1)
            tot_cov[m].append(per_series_cov.mean())
            wid = (Hh - L)
            nat_w = (hi[tst] - lo[tst]).mean(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.nanmean(np.where(np.isfinite(wid), wid, np.nan), axis=1) / np.maximum(nat_w, 1e-12)
            ser_wr[m].extend([float(x) for x in r[np.isfinite(r)]])
            fin = np.isfinite(wid)
            ds_w_sum[m][p["name"]] = float(wid[fin].sum()) / max(int(fin.sum()), 1)
            for b in range(N_BINS):
                sel = sbin[tst] == b
                if sel.any():
                    bin_cov[m][b].extend(per_series_cov[sel].tolist())
                    bin_ds[m][b].extend([p["name"]] * int(sel.sum()))
                    rb = r[sel]
                    bin_wr[m][b].extend([float(x) for x in rb[np.isfinite(rb)]])

    # ---- report ----
    print(f"pooled test series across {len(packs)} datasets. Target coverage {1-ALPHA:.0%}.\n")
    hdr = "shift bin | " + " | ".join(f"{m:>14}" for m in METHODS)
    print(hdr); print("-" * len(hdr))
    finalcov = {m: [] for m in METHODS}
    for b in range(N_BINS):
        cells = []
        for m in METHODS:
            c = np.mean(bin_cov[m][b]) * 100
            finalcov[m].append(c)
            cells.append(f"{c:>13.1f}%")
        print(f"{b+1:>9} | " + " | ".join(cells))
    print("-" * len(hdr))
    print("  overall | " + " | ".join(f"{np.mean(tot_cov[m])*100:>13.1f}%" for m in METHODS))

    # bootstrap 95% CI per (method, bin), resampling the per-series coverages within the bin
    rng = np.random.default_rng(0)
    N_BOOT = 2000
    ci = {m: [] for m in METHODS}
    for m in METHODS:
        for b in range(N_BINS):
            v = np.asarray(bin_cov[m][b], dtype=float)
            if v.size == 0:
                ci[m].append((float("nan"), float("nan"))); continue
            draws = rng.choice(v, size=(N_BOOT, v.size), replace=True).mean(axis=1) * 100
            ci[m].append((float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))))
    # paired bootstrap of (scheme - native) on the identical per-series coverages
    paired = {m: [] for m in METHODS if m != "native"}
    for m in paired:
        for b in range(N_BINS):
            a = np.asarray(bin_cov[m][b], dtype=float)
            n0 = np.asarray(bin_cov["native"][b], dtype=float)
            if a.size == 0 or a.size != n0.size:
                paired[m].append(None); continue
            d = (a - n0) * 100
            idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
            draws = d[idx].mean(axis=1)
            lo_d, hi_d = np.percentile(draws, [2.5, 97.5])
            paired[m].append({"diff_pts": float(d.mean()), "ci95": [float(lo_d), float(hi_d)],
                              "n": int(d.size), "excludes_zero": bool(lo_d > 0 or hi_d < 0)})
    # Bonferroni-adjusted paired interval in the high-shift bin. The family declared for THIS
    # experiment is its own paired cells (one per scheme per bin), all of which the paper reports.
    # The online experiment declares its own family separately; the two are not pooled, and the
    # paper states the static and online bounds separately for that reason.
    NFAM = (len(METHODS) - 1) * N_BINS
    pl = 100.0 * (0.05 / NFAM) / 2.0
    N_BOOT_BONF = 200000
    rng_b = np.random.default_rng(4242)
    paired_bonf = {}
    for m in paired:
        a = np.asarray(bin_cov[m][N_BINS - 1], dtype=float)
        n0 = np.asarray(bin_cov["native"][N_BINS - 1], dtype=float)
        if a.size == 0 or a.size != n0.size:
            paired_bonf[m] = None; continue
        d = (a - n0) * 100
        idx = rng_b.integers(0, d.size, size=(N_BOOT_BONF, d.size))
        draws = d[idx].mean(axis=1)
        lo_d, hi_d = np.percentile(draws, [pl, 100.0 - pl])
        paired_bonf[m] = {"diff_pts": float(d.mean()), "ci95": [float(lo_d), float(hi_d)],
                          "n": int(d.size), "n_boot": N_BOOT_BONF, "family_size": NFAM,
                          "percentiles": [pl, 100.0 - pl],
                          "excludes_zero": bool(lo_d > 0 or hi_d < 0)}
    print(f"\nHIGH-SHIFT BIN, Bonferroni over {NFAM} intervals ({N_BOOT_BONF} resamples):")
    for m, v in paired_bonf.items():
        if v is None:
            print(f"  {m:32} n/a"); continue
        print(f"  {m:32} {v['diff_pts']:+5.1f} adjusted CI [{v['ci95'][0]:+5.2f},{v['ci95'][1]:+5.2f}]"
              f"  excludes 0: {v['excludes_zero']}")

    # PER-DATASET decomposition of the failing bin. The pooled paired null there is an average over
    # four datasets whose effects run in opposite directions and individually clear correction, so
    # reporting only the pooled cell would describe a mean as if it were a family-level exclusion.
    NF_DS = (len(METHODS) - 1) * len(packs)
    pl_ds = 100.0 * (0.05 / NF_DS) / 2.0
    rng_ds = np.random.default_rng(2468)
    per_ds = {}
    ds_lab = np.asarray(bin_ds["native"][N_BINS - 1], dtype=object)
    print(f"\nHIGH-SHIFT BIN, PER DATASET (paired vs native; * = 95% CI excludes 0, "
          f"B = also survives Bonferroni over the {NF_DS} per-dataset cells):")
    for nm in [pk["name"] for pk in packs]:
        sel = np.array([str(x) == nm for x in ds_lab])
        if not sel.any():
            continue
        nsel = int(sel.sum())
        natv = np.asarray(bin_cov["native"][N_BINS - 1], dtype=float)[sel]
        row = {"n": nsel, "native_coverage_pct": float(natv.mean() * 100), "arms": {}}
        print(f"  {nm:16} n={nsel:3d}  native={natv.mean()*100:5.1f}%")
        for m in METHODS[1:]:
            a = np.asarray(bin_cov[m][N_BINS - 1], dtype=float)[sel]
            diff = (a - natv) * 100
            idx = rng_ds.integers(0, nsel, size=(20000, nsel))
            dr = diff[idx].mean(axis=1)
            lo, hi = np.percentile(dr, [2.5, 97.5])
            blo, bhi = np.percentile(dr, [pl_ds, 100.0 - pl_ds])
            row["arms"][m] = {"diff_pts": float(diff.mean()), "ci95": [float(lo), float(hi)],
                              "ci_bonferroni": [float(blo), float(bhi)],
                              "excludes_zero": bool(lo > 0 or hi < 0),
                              "excludes_zero_adjusted": bool(blo > 0 or bhi < 0)}
            flag = ("*" if (lo > 0 or hi < 0) else " ") + ("B" if (blo > 0 or bhi < 0) else " ")
            print(f"      {m:32} {diff.mean():+6.2f} [{lo:+6.2f},{hi:+6.2f}] {flag}")
        per_ds[nm] = row

    all_ess = np.concatenate([np.asarray(v) for v in ess_rows.values()])
    ess_summary = {"median": float(np.median(all_ess)), "min": float(all_ess.min()),
                   "max": float(all_ess.max()), "n_cal_series_per_dataset":
                   {pk["name"]: int(len(pk["shift"]) // 2) for pk in packs}}
    print(f"\nWEIGHTED ARM, effective sample size of the kernel weights over calibration SERIES: "
          f"median {ess_summary['median']:.1f}, min {ess_summary['min']:.1f}, "
          f"max {ess_summary['max']:.1f} (calibration halves: "
          f"{ess_summary['n_cal_series_per_dataset']})")

    band_out = {}
    print("\nWEIGHTED ARM, bandwidth sensitivity (high-shift bin coverage %):")
    for mult in sorted(band_sens):
        cv = np.concatenate(band_sens[mult]["cov"]); bb = np.concatenate(band_sens[mult]["bin"])
        per_bin = [float(cv[bb == b].mean() * 100) if (bb == b).any() else float("nan")
                   for b in range(N_BINS)]
        band_out[f"{0.5*mult:g}sigma"] = per_bin
        print(f"  bandwidth {0.5*mult:g} sigma: " + "  ".join(f"{x:5.1f}" for x in per_bin))

    n_inf = sum(len(v) for v in inf_rows.values())
    print(f"\nWEIGHTED ARM DIAGNOSTIC: infinite-radius rows = {n_inf} "
          f"of {sum(len(p['shift'])//2 for p in packs)} test series  detail={inf_rows}")
    print("\nPAIRED bootstrap of (scheme - native) per bin, same series in both arms:")
    for m in paired:
        cells = []
        for b in range(N_BINS):
            v = paired[m][b]
            cells.append("n/a" if v is None else
                         f"{v['diff_pts']:+5.1f} [{v['ci95'][0]:+5.1f},{v['ci95'][1]:+5.1f}]"
                         + ("*" if v['excludes_zero'] else " "))
        print(f"  {m:24} " + " | ".join(cells))
    print("  (* = 95% CI excludes zero)")

    print("\nbootstrap 95% CIs (2,000 resamples of series within each bin):")
    for b in range(N_BINS):
        cells = " | ".join(f"{ci[m][b][0]:5.1f}-{ci[m][b][1]:5.1f}" for m in METHODS)
        print(f"  bin {b+1} (n={len(bin_cov['native'][b]):3d}) | {cells}")
    wr = {m: float(np.median(ser_wr[m])) for m in METHODS}
    wr_by_ds = {m: {d: ds_w_sum[m][d] / ds_w_sum["native"][d] for d in ds_w_sum[m]}
                for m in METHODS}
    print(" width x  | " + " | ".join(f"{wr[m]:>13.2f} " for m in METHODS)
          + "   (MEDIAN per-series ratio; no arithmetic mean of ratios anywhere)")
    wr_by_bin = {m: [float(np.median(bin_wr[m][b])) if bin_wr[m][b] else float("nan")
                     for b in range(N_BINS)] for m in METHODS}
    print("\nwidth ratio vs native, MEDIAN per-series, BY EVALUATION BIN (the reallocation the "
          "all-bin summary hides):")
    for m in METHODS:
        print(f"  {m:32} " + "  ".join(f"{x:5.2f}" for x in wr_by_bin[m]))

    print("\nwidth ratio vs native, pooled WITHIN each dataset (scales differ by orders of magnitude,"
          " so these are not pooled across datasets):")
    for m in METHODS:
        print(f"  {m:32} " + "  ".join(f"{d}={wr_by_ds[m][d]:.2f}" for d in sorted(wr_by_ds[m])))

    out = dict(script="conformal_fix.py", model=MODEL, datasets=[p["name"] for p in packs],
               alpha=ALPHA, n_bins=N_BINS, max_series_per_dataset=MAX_SERIES,
               shift_bin_edges=[float(x) for x in edges],
               spearman_predicted_vs_realized_shift={"rho": float(_rho), "p": float(_p)},
               spearman_persistence_null={"rho": float(_rn), "p": float(_pn)},
               weighted_arm_infinite_radius_rows=int(sum(len(v) for v in inf_rows.values())),
               weighted_arm_infinite_radius_detail={k: len(v) for k, v in inf_rows.items()},
               n_test_series=int(sum(len(pk["shift"]) // 2 for pk in packs)),
               mechanism_by_dataset=percap,
               n_per_bin_test={m: [len(bin_cov[m][b]) for b in range(N_BINS)] for m in METHODS},
               coverage_pct_by_bin={m: [float(x) for x in finalcov[m]] for m in METHODS},
               coverage_ci95_by_bin={m: [list(x) for x in ci[m]] for m in METHODS},
               paired_diff_vs_native_by_bin=paired,
               paired_diff_vs_native_high_bin_bonferroni=paired_bonf,
               high_bin_paired_by_dataset=per_ds,
               bonferroni_family_size_per_dataset=NF_DS,
               bonferroni_family_size_static=NFAM,
               weighted_arm_kernel_ess_over_cal_series=ess_summary,
               weighted_arm_bandwidth_sensitivity_coverage_pct=band_out,
               overall_coverage_pct={m: float(np.mean(tot_cov[m]) * 100) for m in METHODS},
               width_ratio_vs_native={m: float(wr[m]) for m in METHODS},
               width_ratio_by_dataset=wr_by_ds,
               width_ratio_by_bin=wr_by_bin,
               width_ratio_definition=("MEDIAN over test series of (that series' mean interval "
                                       "width / its own native mean width). Reported per dataset "
                                       "as well, because dataset widths differ by orders of "
                                       "magnitude, which makes both a pooled ratio of raw widths "
                                       "and an arithmetic mean of per-dataset ratios misleading."),
               observable_bin_edges_fit_on="calibration halves only",
               note=("Deterministic: Chronos-Bolt quantile head, even/odd cal/test split, no RNG. "
                     "Paper Table 1 quotes bin 1 as 'low' and bin 5 as 'high'. "
                     "'adaptive-CQR' here is the paper's 'shift-keyed CQR (obs.)'."))
    npz = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "conformal_fix_per_series.npz")
    np.savez_compressed(npz, methods=np.array(METHODS, dtype=object),
                        bin_edges=np.asarray(edges, dtype=float),
                        **{f"cov::{m}::bin{b}": np.asarray(bin_cov[m][b], dtype=float)
                           for m in METHODS for b in range(N_BINS)},
                        **{f"ds::{m}::bin{b}": np.asarray(bin_ds[m][b], dtype=object)
                           for m in METHODS for b in range(N_BINS)},
                        **{f"wr::{m}::bin{b}": np.asarray(bin_wr[m][b], dtype=float)
                           for m in METHODS for b in range(N_BINS)})
    print(f"per-series coverage vectors -> {npz}")

    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conformal_fix_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nJSON -> {dst}")

    # ---- figure ----
    mids = [np.mean(allshift[(np.digitize(allshift, edges[1:-1]) == b)]) for b in range(N_BINS)]
    colors = {"native": "#c0392b", "global-CQR": "#e67e22", "normalized-CQR": "#8e44ad",
              "shift-keyed CQR (obs.)": "#27ae60", "weighted-CQR (obs., localized)": "#16a085",
              "persistence-keyed CQR (obs.)": "#7f8c8d", "mondrian-CQR (oracle)": "#2980b9"}
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.axhline((1 - ALPHA) * 100, ls="--", c="gray", label="nominal 80%")
    for m in METHODS:
        ax.plot(mids, finalcov[m], "o-", lw=2, c=colors[m], label=m)
    ax.set(xlabel="distribution shift  |Δmean|/σ(context)",
           ylabel="empirical coverage (%)",
           title="No fixed-rule wrapper, weighted conformal included, lifts the high-shift bin;\n"
                 "the oracle does. Native OVER-covers in bins 1-4 (Chronos-Bolt, 80%)",
           ylim=(40, 100))
    ax.legend(fontsize=8)
    fig.tight_layout()
    pth = os.path.join(OUT, "fig_conformal_fix.png")
    fig.savefig(pth, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {pth}")


if __name__ == "__main__":
    main()
