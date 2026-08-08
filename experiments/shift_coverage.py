"""
Shift-axis experiment (Paper 3, headline): does a frozen TSFM's native prediction
interval keep its nominal coverage when the forecast window DRIFTS from its context?

Two real-data cuts (NO synthetic perturbation), frozen Chronos-Bolt zero-shot:
  (A) LEAD-TIME cut: coverage at forecast step 1..H. Forecasting further out IS a
      growing shift from the context -> needs no shift score at all.
  (B) REGIME-SHIFT cut: per series, a robust scale-free shift score
        shift = |mean(target) - mean(tail)| / robust_scale(context)
      binned into quintiles; coverage of the native interval per bin.

Robustness fixes vs v1: robust scale (max of context-std and a fraction of series
level) so near-constant contexts don't explode the score; degenerate series dropped;
MPIW normalized per dataset before pooling (raw widths aren't comparable across scales).

Laptop/MPS, public data, $0 API.
"""
import os, warnings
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
NOMINAL, LO, HI = 0.80, 0.10, 0.90
N_BINS = 5
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def predict_dataset(pipe, name):
    """Frozen zero-shot native intervals. Returns lo,hi,tgt [n,H], shift[n], H."""
    ds = get_dataset(name)
    H = ds.metadata.prediction_length
    contexts, targets, shifts = [], [], []
    for i, s in enumerate(ds.test):
        if i >= MAX_SERIES:
            break
        y = np.asarray(s["target"], dtype=np.float32)
        y = y[np.isfinite(y)]
        if len(y) <= 2 * H + 10:
            continue
        ctx, tgt = y[:-H], y[-H:]
        tail = ctx[-max(H, 20):]
        # robust scale: guard against near-constant contexts blowing up the score
        scale = max(np.std(ctx), 0.01 * (abs(np.mean(ctx)) + 1e-6))
        if np.std(ctx) < 1e-6 * (abs(np.mean(ctx)) + 1e-6):   # degenerate series
            continue
        shift = abs(float(np.mean(tgt)) - float(np.mean(tail))) / scale
        contexts.append(torch.tensor(ctx)); targets.append(tgt); shifts.append(shift)
    if not contexts:
        return None
    q, _ = pipe.predict_quantiles(context=contexts, prediction_length=H,
                                  quantile_levels=[LO, 0.5, HI])
    q = q.cpu().numpy()
    return dict(lo=q[:, :, 0], hi=q[:, :, 2], tgt=np.stack(targets),
               shift=np.array(shifts), H=H, name=name)


def main():
    print(f"device={DEVICE}  model={MODEL}  native {NOMINAL:.0%} interval [{LO},{HI}]\n")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)
    packs = []
    for name in DATASETS:
        try:
            p = predict_dataset(pipe, name)
            if p:
                inside = (p["tgt"] >= p["lo"]) & (p["tgt"] <= p["hi"])
                print(f"  {name}: {len(p['shift'])} series H={p['H']}  "
                      f"overall cov={inside.mean()*100:.1f}%  median shift={np.median(p['shift']):.2f}")
                packs.append(p)
        except Exception as e:
            print(f"  {name}: SKIPPED ({type(e).__name__}: {e})")

    # ---------- (A) LEAD-TIME cut: coverage vs normalized forecast step ----------
    print(f"\n(A) LEAD-TIME cut — coverage at relative horizon (pooled, per-dataset normalized)")
    GRID = np.linspace(0, 1, 6)[1:]     # 0.2..1.0 of each dataset's horizon
    lead_cov = []
    for g in GRID:
        vals = []
        for p in packs:
            step = min(int(np.ceil(g * p["H"])) - 1, p["H"] - 1)
            inside = (p["tgt"][:, step] >= p["lo"][:, step]) & (p["tgt"][:, step] <= p["hi"][:, step])
            vals.append(inside.mean())
        lead_cov.append(np.mean(vals))
    print(f"{'rel horizon':>11} | {'coverage':>9}")
    print("-" * 25)
    for g, c in zip(GRID, lead_cov):
        print(f"{g:>11.1f} | {c*100:8.1f}%")

    # ---------- (B) REGIME-SHIFT cut: coverage vs shift quintile (per-series cov) ----------
    shift = np.concatenate([p["shift"] for p in packs])
    scov = np.concatenate([((p["tgt"] >= p["lo"]) & (p["tgt"] <= p["hi"])).mean(axis=1) for p in packs])
    # per-dataset normalized MPIW, then pooled
    nmpiw = np.concatenate([((p["hi"] - p["lo"]).mean(axis=1) /
                             (p["hi"] - p["lo"]).mean()) for p in packs])
    edges = np.quantile(shift, np.linspace(0, 1, N_BINS + 1)); edges[-1] += 1e-9
    binidx = np.clip(np.digitize(shift, edges[1:-1]), 0, N_BINS - 1)
    print(f"\n(B) REGIME-SHIFT cut — {len(shift)} series, native {NOMINAL:.0%} interval")
    print(f"{'bin':>3} | {'shift range':>14} | {'n':>4} | {'coverage':>9} | {'norm MPIW':>9}")
    print("-" * 56)
    bin_cov, bin_mid = [], []
    for k in range(N_BINS):
        m = binidx == k
        bin_cov.append(scov[m].mean()); bin_mid.append(shift[m].mean())
        print(f"{k+1:>3} | {edges[k]:5.2f}-{edges[k+1]:6.2f} | {m.sum():>4} | "
              f"{scov[m].mean()*100:8.1f}% | {nmpiw[m].mean():9.2f}")
    print(f"\nCOLLAPSE: {bin_cov[0]*100:.1f}% (low) -> {bin_cov[-1]*100:.1f}% (high)  "
          f"drop={ (bin_cov[0]-bin_cov[-1])*100:.1f} pts")

    # ---------- figure (both cuts) ----------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].axhline(NOMINAL*100, ls="--", c="gray", label=f"nominal {NOMINAL:.0%}")
    ax[0].plot(GRID, [c*100 for c in lead_cov], "o-", c="#2c3e50", lw=2)
    ax[0].set(xlabel="relative forecast horizon (step / H)",
              ylabel="empirical coverage (%)", title="(A) coverage vs lead time", ylim=(0, 100))
    ax[0].legend()
    ax[1].axhline(NOMINAL*100, ls="--", c="gray", label=f"nominal {NOMINAL:.0%}")
    ax[1].plot(bin_mid, [c*100 for c in bin_cov], "o-", c="#c0392b", lw=2)
    ax[1].set(xlabel="distribution shift  |Δmean|/σ(context)",
              ylabel="empirical coverage (%)", title="(B) coverage vs regime shift", ylim=(0, 100))
    ax[1].legend()
    fig.suptitle("Frozen Chronos-Bolt: native 80% interval coverage under shift", y=1.02)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_shift_collapse.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {p}")


if __name__ == "__main__":
    main()
