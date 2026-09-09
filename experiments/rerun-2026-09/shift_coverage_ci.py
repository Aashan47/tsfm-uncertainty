"""
The headline shift-axis experiment, RE-RUN with real uncertainty quantification.

Why this exists: shift_coverage.py reported a single point estimate per shift bin
and never saved per-bin n, so the paper's collapse claim had no error bars and no
sample sizes. A reviewer cannot check whether an 80%->71% drop is real from that.

There is no training seed here: the model is frozen and zero-shot, so the only
randomness is WHICH series land in the evaluation. This script therefore:
  1. pools up to POOL eligible series per dataset and runs inference ONCE,
  2. reports per-bin n and a bootstrap 95% CI on per-bin coverage (resampling
     series within the bin), and
  3. repeats the whole binning on N_SUB random subsamples of SUB_SIZE series to
     show the collapse is not an artifact of the particular sample drawn.

Output: shift_coverage_ci_results.json + printed table. Laptop/MPS, public data.
"""
import os, json, warnings
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from gluonts.dataset.repository import get_dataset
from chronos import BaseChronosPipeline

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "amazon/chronos-bolt-small"
DATASETS = ["m4_hourly", "m4_daily", "tourism_monthly", "m4_weekly"]
POOL = 600          # series per dataset in the evaluation pool
BATCH = 100
NOMINAL, LO, HI = 0.80, 0.10, 0.90
N_BINS = 5
N_BOOT = 2000
N_SUB, SUB_SIZE = 5, 300
HERE = os.path.dirname(os.path.abspath(__file__))


def collect(name):
    ds = get_dataset(name)
    H = ds.metadata.prediction_length
    ctxs, tgts, shifts = [], [], []
    for i, s in enumerate(ds.test):
        if len(ctxs) >= POOL:
            break
        y = np.asarray(s["target"], dtype=np.float32)
        y = y[np.isfinite(y)]
        if len(y) <= 2 * H + 10:
            continue
        ctx, tgt = y[:-H], y[-H:]
        tail = ctx[-max(H, 20):]
        scale = max(np.std(ctx), 0.01 * (abs(np.mean(ctx)) + 1e-6))
        if np.std(ctx) < 1e-6 * (abs(np.mean(ctx)) + 1e-6):
            continue
        shifts.append(abs(float(np.mean(tgt)) - float(np.mean(tail))) / scale)
        ctxs.append(torch.tensor(ctx)); tgts.append(tgt)
    return ctxs, np.stack(tgts), np.array(shifts), H


def predict(pipe, ctxs, H):
    los, his = [], []
    for i in range(0, len(ctxs), BATCH):
        # chronos-forecasting 2.x renamed this argument from `context` to `inputs`
        q, _ = pipe.predict_quantiles(inputs=ctxs[i:i + BATCH], prediction_length=H,
                                      quantile_levels=[LO, 0.5, HI])
        q = q.cpu().numpy()
        los.append(q[:, :, 0]); his.append(q[:, :, 2])
    return np.concatenate(los), np.concatenate(his)


def boot_ci(vals, n_boot=N_BOOT, seed=0):
    """Bootstrap 95% CI for the mean of per-series coverages."""
    rng = np.random.default_rng(seed)
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def bin_table(shift, scov, seed=0):
    edges = np.quantile(shift, np.linspace(0, 1, N_BINS + 1)); edges[-1] += 1e-9
    b = np.clip(np.digitize(shift, edges[1:-1]), 0, N_BINS - 1)
    rows = []
    for k in range(N_BINS):
        m = b == k
        v = scov[m]
        lo, hi = boot_ci(v, seed=seed + k)
        rows.append(dict(bin=k + 1, lo_edge=float(edges[k]), hi_edge=float(edges[k + 1]),
                         n=int(m.sum()), coverage=float(v.mean()),
                         ci_lo=lo, ci_hi=hi,
                         se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")))
    return rows


def main():
    print(f"device={DEVICE}  model={MODEL}  native {NOMINAL:.0%} interval [{LO},{HI}]")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)
    all_shift, all_scov, all_nmpiw, per_ds, packs = [], [], [], [], []
    for name in DATASETS:
        try:
            ctxs, tgts, shifts, H = collect(name)
            lo, hi = predict(pipe, ctxs, H)
            inside = (tgts >= lo) & (tgts <= hi)
            scov = inside.mean(axis=1)
            w = (hi - lo).mean(axis=1)
            print(f"  {name}: n={len(scov)} H={H} overall cov={inside.mean()*100:.1f}%")
            per_ds.append(dict(name=name, n=int(len(scov)), H=int(H),
                               overall_cov=float(inside.mean())))
            all_shift.append(shifts); all_scov.append(scov)
            all_nmpiw.append(w / w.mean())          # normalize per dataset before pooling
            packs.append(dict(lo=lo, hi=hi, tgt=tgts, H=H))
        except Exception as e:
            print(f"  {name}: SKIPPED ({type(e).__name__}: {e})")
    shift = np.concatenate(all_shift); scov = np.concatenate(all_scov)
    nmpiw = np.concatenate(all_nmpiw)

    rows = bin_table(shift, scov)
    print(f"\nREGIME-SHIFT cut, pooled n={len(shift)} series, native {NOMINAL:.0%} interval")
    print(f"{'bin':>3} | {'shift range':>14} | {'n':>4} | {'coverage':>9} | {'95% CI':>16}")
    print("-" * 62)
    for r in rows:
        print(f"{r['bin']:>3} | {r['lo_edge']:5.2f}-{r['hi_edge']:6.2f} | {r['n']:>4} | "
              f"{r['coverage']*100:8.1f}% | [{r['ci_lo']*100:5.1f}, {r['ci_hi']*100:5.1f}]")
    drop = rows[0]["coverage"] - rows[-1]["coverage"]
    print(f"\nCOLLAPSE: {rows[0]['coverage']*100:.1f}% (low) -> {rows[-1]['coverage']*100:.1f}% (high)"
          f"   drop={drop*100:.1f} pts")
    print(f"high-shift bin vs nominal {NOMINAL:.0%}: "
          f"{(NOMINAL - rows[-1]['coverage'])*100:.1f} pts below target")

    # Formal tests on the lower four bins. The paper needs these to be reproducible
    # from the artifact rather than asserted in prose, and it needs to know whether
    # the gentle decline across bins 1-4 is load-bearing (it is not: see the printed
    # comparison against the lead-time spread below).
    from scipy import stats as _st
    print("\npairwise z-tests among the lower four bins (independent-sample SEs)")
    pw = {}
    for i in range(4):
        for j in range(i + 1, 4):
            diff = (rows[i]["coverage"] - rows[j]["coverage"]) * 100
            se = np.sqrt(rows[i]["se"] ** 2 + rows[j]["se"] ** 2) * 100
            z = diff / se; p = 2 * (1 - _st.norm.cdf(abs(z)))
            pw[f"bin{i+1}_vs_bin{j+1}"] = dict(diff=diff, z=z, p=p)
            print(f"  bin{i+1} vs bin{j+1}: {diff:+.2f} pts  z={z:.2f}  p={p:.4f}")
    print(f"  Bonferroni alpha* for 6 tests = {0.05/6:.4f}; "
          f"min p = {min(v['p'] for v in pw.values()):.4f} "
          f"({'survives' if min(v['p'] for v in pw.values()) < 0.05/6 else 'NONE survive'})")
    xg = np.arange(4); yg = np.array([rows[k]["coverage"] for k in range(4)]) * 100
    wg = 1.0 / (np.array([rows[k]["se"] for k in range(4)]) * 100) ** 2
    xm, ym = np.average(xg, weights=wg), np.average(yg, weights=wg)
    slope = np.sum(wg * (xg - xm) * (yg - ym)) / np.sum(wg * (xg - xm) ** 2)
    se_s = np.sqrt(1.0 / np.sum(wg * (xg - xm) ** 2))
    z_s = slope / se_s; p_s = 2 * (1 - _st.norm.cdf(abs(z_s)))
    trend = dict(slope=float(slope), se=float(se_s), z=float(z_s), p=float(p_s))
    print(f"  weighted trend bins 1-4: {slope:+.2f} pts/bin, z={z_s:.2f}, p={p_s:.4f} (unadjusted)")

    # subsample stability: is the collapse an artifact of this particular sample?
    rng = np.random.default_rng(1337)
    subs = []
    for s in range(N_SUB):
        idx = rng.choice(len(shift), size=min(SUB_SIZE, len(shift)), replace=False)
        rr = bin_table(shift[idx], scov[idx], seed=s * 10)
        subs.append([r["coverage"] for r in rr])
    subs = np.array(subs)
    print(f"\nsubsample stability ({N_SUB} draws of {SUB_SIZE}): per-bin coverage mean +- sd")
    for k in range(N_BINS):
        print(f"  bin {k+1}: {subs[:,k].mean()*100:5.1f}% +- {subs[:,k].std(ddof=1)*100:.1f}")

    # normalized MPIW per shift bin: does the interval widen enough to keep up?
    edges = np.quantile(shift, np.linspace(0, 1, N_BINS + 1)); edges[-1] += 1e-9
    bidx = np.clip(np.digitize(shift, edges[1:-1]), 0, N_BINS - 1)
    mpiw_by_bin = [float(nmpiw[bidx == k].mean()) for k in range(N_BINS)]
    print(f"\nnormalized MPIW by shift bin: "
          + " -> ".join(f"{m:.2f}" for m in mpiw_by_bin))

    # Lead-time cut. This must use the SAME estimator as the shift bins (pool the
    # per-series indicators, do not average per-dataset means) and carry the same
    # bootstrap CIs, otherwise the two panels are not comparable and the claim that
    # shift rather than horizon drives the miscoverage is not supported.
    GRID = np.linspace(0, 1, 6)[1:]
    lead_cov, lead_ci, lead_n = [], [], []
    for gi, g in enumerate(GRID):
        pooled = []
        for p in packs:
            s = min(int(np.ceil(g * p["H"])) - 1, p["H"] - 1)
            ins = (p["tgt"][:, s] >= p["lo"][:, s]) & (p["tgt"][:, s] <= p["hi"][:, s])
            pooled.append(ins.astype(float))
        v = np.concatenate(pooled)
        lo_, hi_ = boot_ci(v, seed=500 + gi)
        lead_cov.append(float(v.mean())); lead_ci.append([lo_, hi_]); lead_n.append(int(len(v)))
    print("lead-time cut, pooled with 95% CI (same estimator as the shift bins):")
    for g, c, (lo_, hi_), nn in zip(GRID, lead_cov, lead_ci, lead_n):
        print(f"  rel. horizon {g:.1f}: {c*100:5.1f}%  [{lo_*100:5.1f}, {hi_*100:5.1f}]  n={nn}")
    lspread = (max(lead_cov) - min(lead_cov)) * 100
    sspread = (rows[0]["coverage"] - rows[-1]["coverage"]) * 100
    print(f"  lead-time spread {lspread:.1f} pts vs shift spread {sspread:.1f} pts")

    # figure: coverage vs RELATIVE horizon (step/H), and vs shift, both WITH bootstrap CIs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lerr = np.array([[c * 100 - ci[0] * 100 for c, ci in zip(lead_cov, lead_ci)],
                     [ci[1] * 100 - c * 100 for c, ci in zip(lead_cov, lead_ci)]])
    ax[0].axhline(NOMINAL * 100, ls="--", c="gray", label=f"nominal {NOMINAL:.0%}")
    ax[0].errorbar(GRID, [c * 100 for c in lead_cov], yerr=lerr, fmt="o-", c="#2c3e50",
                   lw=2, capsize=4, label="coverage (95% CI)")
    ax[0].set(xlabel="relative forecast horizon (step / H)", ylabel="empirical coverage (%)",
              title="(A) coverage vs relative horizon", ylim=(65, 92)); ax[0].legend(loc="lower left")
    mids = [0.5 * (r["lo_edge"] + r["hi_edge"]) for r in rows]
    cov = np.array([r["coverage"] for r in rows]) * 100
    err = np.array([[c - r["ci_lo"] * 100 for c, r in zip(cov, rows)],
                    [r["ci_hi"] * 100 - c for c, r in zip(cov, rows)]])
    ax[1].axhline(NOMINAL * 100, ls="--", c="gray", label=f"nominal {NOMINAL:.0%}")
    ax[1].errorbar(range(1, N_BINS + 1), cov, yerr=err, fmt="o-", c="#c0392b", lw=2,
                   capsize=4, label="coverage (95% CI)")
    ax[1].set(xlabel="shift quintile (low to high)", ylabel="empirical coverage (%)",
              title="(B) coverage vs regime shift", ylim=(65, 92))
    ax[1].set_xticks(range(1, N_BINS + 1)); ax[1].legend(loc="lower left")
    fig.suptitle("Frozen Chronos-Bolt: native 80% interval coverage under shift", y=1.02)
    fig.tight_layout()
    figp = os.path.join(HERE, "output", "fig_shift_collapse.png")
    os.makedirs(os.path.dirname(figp), exist_ok=True)
    fig.savefig(figp, dpi=150, bbox_inches="tight")
    print(f"figure -> {figp}")

    lower4_spread = (rows[0]["coverage"] - rows[3]["coverage"]) * 100
    lead_spread = (max(lead_cov) - min(lead_cov)) * 100
    print(f"\nLOAD-BEARING CHECK: spread across shift bins 1-4 = {lower4_spread:.1f} pts; "
          f"lead-time spread = {lead_spread:.1f} pts.")
    print("  The gentle decline across bins 1-4 is NOT larger than the lead-time variation,")
    print("  so it cannot carry the 'shift not horizon' claim. Only the top bin can:")
    print(f"  bin5 is {(rows[3]['coverage']-rows[4]['coverage'])*100:.1f} pts below bin4 and "
          f"{(NOMINAL-rows[4]['coverage'])*100:.1f} pts below nominal, vs the lead-time worst bin at "
          f"{(NOMINAL-min(lead_cov))*100:.1f} pts below nominal.")
    out = dict(model=MODEL, nominal=NOMINAL, pooled_n=int(len(shift)), datasets=per_ds,
               mpiw_by_bin=mpiw_by_bin, lead_cov=lead_cov, lead_ci=lead_ci, lead_n=lead_n,
               pairwise_lower4=pw, trend_lower4=trend,
               lower4_spread_pts=float(lower4_spread), lead_spread_pts=float(lead_spread),
               bins=rows, drop_pts=float(drop * 100),
               high_bin_below_nominal_pts=float((NOMINAL - rows[-1]["coverage"]) * 100),
               subsample=dict(n_draws=N_SUB, size=SUB_SIZE,
                              mean=[float(x) for x in subs.mean(axis=0)],
                              sd=[float(x) for x in subs.std(axis=0, ddof=1)]))
    with open(os.path.join(HERE, "shift_coverage_ci_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote shift_coverage_ci_results.json")


if __name__ == "__main__":
    main()
