"""
Two confound checks on the Section 2 shift diagnosis, both raised by the 2026-09-04 review gates.

The diagnosis pools 1,739 series over four GluonTS datasets and bins them into global shift
quintiles. Two objections follow immediately, and neither was answered in the paper:

  (a) DATASET COMPOSITION. The four datasets have different overall coverage (78.6 to 86.4%), and
      the quintiles are global, so bin membership is imbalanced by dataset. The "collapse" could be
      a composition artifact: the top bin may simply hold more of the worst-covered dataset.
      Check: recompute per-bin coverage after removing each dataset's own mean coverage
      (dataset-demeaning), and separately recompute the quintile cut WITHIN each dataset.

  (b) THE SHIFT SCORE'S DENOMINATOR. s = |mean(target) - mean(context tail)| / sigma(context)
      puts quiet-context series in the top bin by construction, so the collapse could be a
      low-sigma effect rather than a shift effect. The paper states this as an unresolved
      alternative reading. Check: bin on sigma(context) ALONE, and separately on a denominator-free
      score |Δmean| / |mean(context)|.

Deterministic: frozen Chronos-Bolt quantile head, no sampling, no RNG. Reproduces the same pooled
set as shift_coverage_ci.py (same datasets, same POOL, same eligibility rule, same shift score).

Output: shift_confound_checks_results.json + printed tables.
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
POOL = 600
BATCH = 100
NOMINAL, LO, HI = 0.80, 0.10, 0.90
N_BINS = 5
HERE = os.path.dirname(os.path.abspath(__file__))


def collect(name):
    """Identical eligibility and shift-score logic to shift_coverage_ci.py."""
    ds = get_dataset(name)
    H = ds.metadata.prediction_length
    ctxs, tgts, shifts, sigmas, relshifts = [], [], [], [], []
    for s in ds.test:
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
        dmean = abs(float(np.mean(tgt)) - float(np.mean(tail)))
        shifts.append(dmean / scale)
        sigmas.append(float(np.std(ctx)))
        # denominator-free alternative: scale by the context LEVEL, not its spread
        relshifts.append(dmean / (abs(float(np.mean(ctx))) + 1e-6))
        ctxs.append(torch.tensor(ctx)); tgts.append(tgt)
    return ctxs, np.stack(tgts), np.array(shifts), np.array(sigmas), np.array(relshifts), H


def predict(pipe, ctxs, H):
    los, his = [], []
    for i in range(0, len(ctxs), BATCH):
        q, _ = pipe.predict_quantiles(inputs=ctxs[i:i + BATCH], prediction_length=H,
                                      quantile_levels=[LO, 0.5, HI])
        q = q.cpu().numpy()
        los.append(q[:, :, 0]); his.append(q[:, :, 2])
    return np.concatenate(los), np.concatenate(his)


def quintile_cov(score, cov, n_bins=N_BINS):
    edges = np.quantile(score, np.linspace(0, 1, n_bins + 1)); edges[-1] += 1e-9
    b = np.clip(np.digitize(score, edges[1:-1]), 0, n_bins - 1)
    return np.array([cov[b == k].mean() * 100 for k in range(n_bins)]), b


def main():
    print(f"device={DEVICE} model={MODEL} nominal={NOMINAL:.0%}\n")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)

    cov, shift, sigma, rel, dsid, Hs = [], [], [], [], [], []
    for di, name in enumerate(DATASETS):
        ctxs, tgts, sh, sg, rl, H = collect(name)
        lo, hi = predict(pipe, ctxs, H)
        c = ((tgts >= lo) & (tgts <= hi)).mean(axis=1)      # per-series coverage
        print(f"  {name}: n={len(c)} H={H} coverage={c.mean()*100:.1f}%")
        cov.append(c); shift.append(sh); sigma.append(sg); rel.append(rl)
        dsid.append(np.full(len(c), di)); Hs.append(np.full(len(c), H))
    cov = np.concatenate(cov); shift = np.concatenate(shift); sigma = np.concatenate(sigma)
    rel = np.concatenate(rel); dsid = np.concatenate(dsid); Hs = np.concatenate(Hs)
    print(f"\npooled n = {len(cov)}   pooled coverage = {cov.mean()*100:.1f}%\n")

    out = {"n": int(len(cov)), "pooled_coverage_pct": float(cov.mean() * 100),
           "datasets": DATASETS, "nominal": NOMINAL}

    # ---- baseline: the published cut ----
    raw, b = quintile_cov(shift, cov)
    out["raw_quintile_coverage_pct"] = [float(x) for x in raw]
    out["n_per_bin"] = [int((b == k).sum()) for k in range(N_BINS)]
    print("RAW shift quintiles (should match the paper):")
    print("  " + "  ".join(f"{x:5.1f}" for x in raw))

    # ---- (a) dataset composition ----
    comp = {DATASETS[d]: [float((dsid[b == k] == d).mean() * 100) for k in range(N_BINS)]
            for d in range(len(DATASETS))}
    out["bin_composition_pct_by_dataset"] = comp
    print("\n(a) dataset composition of each bin (%):")
    for d, name in enumerate(DATASETS):
        print(f"  {name:18} " + "  ".join(f"{x:5.1f}" for x in comp[name]))

    dm = cov.copy()
    for d in range(len(DATASETS)):
        m = dsid == d
        dm[m] = cov[m] - cov[m].mean()                      # remove each dataset's own mean
    demeaned = np.array([dm[b == k].mean() * 100 + cov.mean() * 100 for k in range(N_BINS)])
    out["dataset_demeaned_quintile_coverage_pct"] = [float(x) for x in demeaned]
    print("\n  dataset-demeaned quintiles (composition removed):")
    print("  " + "  ".join(f"{x:5.1f}" for x in demeaned))
    print(f"  raw drop q1->q5 {raw[0]-raw[4]:.1f} pts   demeaned drop {demeaned[0]-demeaned[4]:.1f} pts"
          f"   -> composition explains {abs((raw[0]-raw[4])-(demeaned[0]-demeaned[4])):.1f} pts")

    within = {}
    print("\n  WITHIN-dataset quintile cut (own bins, own series):")
    for d, name in enumerate(DATASETS):
        m = dsid == d
        wc, _ = quintile_cov(shift[m], cov[m])
        within[name] = [float(x) for x in wc]
        print(f"  {name:18} " + "  ".join(f"{x:5.1f}" for x in wc) + f"   q5-q1 {wc[4]-wc[0]:+6.1f}")
    out["within_dataset_quintile_coverage_pct"] = within

    # ---- (b) the sigma denominator ----
    signorm = np.zeros_like(sigma)
    for d in range(len(DATASETS)):
        m = dsid == d
        signorm[m] = sigma[m] / (np.median(sigma[m]) + 1e-12)   # comparable across scales
    sig_cov, _ = quintile_cov(signorm, cov)
    out["sigma_only_quintile_coverage_pct"] = [float(x) for x in sig_cov]
    print("\n(b) binning on sigma(context) ALONE (within-dataset normalized):")
    print("  " + "  ".join(f"{x:5.1f}" for x in sig_cov) + f"   spread {sig_cov.max()-sig_cov.min():.1f} pts")

    from scipy.stats import spearmanr
    rho, pval = spearmanr(shift, signorm)
    out["spearman_shift_vs_sigma"] = {"rho": float(rho), "p": float(pval)}
    print(f"  Spearman(shift score, normalized sigma) = {rho:+.3f} (p={pval:.3g})")

    rel_cov, _ = quintile_cov(rel, cov)
    out["denominator_free_quintile_coverage_pct"] = [float(x) for x in rel_cov]
    print("\n  denominator-free score |dmean|/|mean(context)|:")
    print("  " + "  ".join(f"{x:5.1f}" for x in rel_cov)
          + f"   top bin {NOMINAL*100-rel_cov[4]:.1f} pts below nominal")

    # ---- horizon per bin: does mean H rise with shift? ----
    meanH = [float(Hs[b == k].mean()) for k in range(N_BINS)]
    out["mean_H_by_bin"] = meanH
    print("\n  mean forecast horizon H per bin: " + "  ".join(f"{x:5.1f}" for x in meanH))

    dst = os.path.join(HERE, "shift_confound_checks_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nJSON -> {dst}")


if __name__ == "__main__":
    main()
