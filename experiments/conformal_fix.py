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
import os, math, warnings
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


def predict_dataset(pipe, name):
    ds = get_dataset(name)
    H = ds.metadata.prediction_length
    ctxs, tgts, shifts, tailm, scales = [], [], [], [], []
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
    if not ctxs:
        return None
    q, _ = pipe.predict_quantiles(context=ctxs, prediction_length=H, quantile_levels=[LO, 0.5, HI])
    q = q.cpu().numpy()
    med = q[:, :, 1]
    # OBSERVABLE shift estimate: model's own predicted level change vs context (no future info)
    shift_hat = np.abs(med.mean(axis=1) - np.array(tailm)) / np.array(scales)
    return dict(lo=q[:, :, 0], hi=q[:, :, 2], tgt=np.stack(tgts),
               shift=np.array(shifts), shift_hat=shift_hat, H=H, name=name)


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
    hedges = np.quantile(allshat, np.linspace(0, 1, N_BINS + 1)); hedges[-1] += 1e-9

    METHODS = ["native", "global-CQR", "normalized-CQR", "adaptive-CQR", "mondrian-CQR"]
    # accumulate per-method, per-bin: list of per-series coverage; and width ratio vs native
    bin_cov = {m: [[] for _ in range(N_BINS)] for m in METHODS}
    tot_cov = {m: [] for m in METHODS}
    tot_wr  = {m: [] for m in METHODS}     # width relative to native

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

        def intervals(method, rows):
            if method == "native":      return lo[rows], hi[rows]
            if method == "global-CQR":  return lo[rows] - Qg, hi[rows] + Qg
            if method == "normalized-CQR": return lo[rows] - Qn * w[rows], hi[rows] + Qn * w[rows]
            if method == "adaptive-CQR":
                q = np.array([Qa[b] for b in hbin[rows]])[:, None]   # observable shift groups
                return lo[rows] - q, hi[rows] + q
            if method == "mondrian-CQR":
                q = np.array([Qm[b] for b in sbin[rows]])[:, None]   # oracle realized-shift groups
                return lo[rows] - q, hi[rows] + q

        base_w = (hi[tst] - lo[tst]).mean()
        for m in METHODS:
            L, Hh = intervals(m, tst)
            per_series_cov = ((tgt[tst] >= L) & (tgt[tst] <= Hh)).mean(axis=1)
            tot_cov[m].append(per_series_cov.mean())
            tot_wr[m].append((Hh - L).mean() / base_w)
            for b in range(N_BINS):
                sel = sbin[tst] == b
                if sel.any():
                    bin_cov[m][b].extend(per_series_cov[sel].tolist())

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
    print(" width x  | " + " | ".join(f"{np.mean(tot_wr[m]):>13.2f} " for m in METHODS))

    # ---- figure ----
    mids = [np.mean(allshift[(np.digitize(allshift, edges[1:-1]) == b)]) for b in range(N_BINS)]
    colors = {"native": "#c0392b", "global-CQR": "#e67e22", "normalized-CQR": "#8e44ad",
              "adaptive-CQR": "#27ae60", "mondrian-CQR": "#2980b9"}
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.axhline((1 - ALPHA) * 100, ls="--", c="gray", label="nominal 80%")
    for m in METHODS:
        ax.plot(mids, finalcov[m], "o-", lw=2, c=colors[m], label=m)
    ax.set(xlabel="distribution shift  |Δmean|/σ(context)",
           ylabel="empirical coverage (%)",
           title="Only oracle shift-grouping restores coverage; deployable conformal cannot\n(frozen Chronos-Bolt, native 80%)", ylim=(40, 100))
    ax.legend(fontsize=8)
    fig.tight_layout()
    pth = os.path.join(OUT, "fig_conformal_fix.png")
    fig.savefig(pth, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {pth}")


if __name__ == "__main__":
    main()
