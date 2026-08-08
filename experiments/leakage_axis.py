"""
Leakage axis (Paper 3, the 'leakage-honest' half of the thesis): does pretraining
LEAKAGE inflate a frozen TSFM's COVERAGE the way it is documented to inflate accuracy?

Ground truth = Chronos's OWN documented split (Ansari et al. 2024, arXiv:2403.07815,
Table 3): Benchmark I (in-domain, IN the training corpus = "leaking") vs Benchmark II
(zero-shot, held out = "non-leaking"). The split is authoritative for CHRONOS-T5, so we
use Chronos-T5 (sampling) as the model — not Chronos-Bolt (whose corpus is unpublished).

Design: frozen Chronos-T5 sampling, true 90% interval. Per series: coverage, scaled
interval width, scaled point error (accuracy sanity check), shift score, frequency.
Confounds handled: (i) compare on the LOW-SHIFT subset to separate leakage from shift;
(ii) report an hourly-only matched-frequency cut, since Benchmark I skews higher-frequency.
Accuracy is a sanity check: leakage is KNOWN to lower error; if leaking is not more
accurate, the split/protocol is wrong. Laptop/MPS, public data, $0 API.
"""
import os, warnings
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gluonts.dataset.repository import get_dataset
from chronos import ChronosPipeline

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LEVELS = [0.05, 0.5, 0.95]      # true 90%
MAX_SERIES, NSAMP, MAXCTX = 50, 20, 300
OUT = os.path.join(os.path.dirname(__file__), "output"); os.makedirs(OUT, exist_ok=True)

# verified from Chronos Table 3 (agent). Reliable auto-download subset, freq-mixed.
# excludes intermittent (car_parts: 0% cov = model failure) & 30-min volatility outlier (taxi)
LEAKING = ["m4_hourly", "m4_daily", "pedestrian_counts", "kdd_cup_2018_without_missing"]
NONLEAKING = ["traffic", "tourism_monthly", "tourism_quarterly",
              "exchange_rate", "m4_quarterly"]


def _get_dataset_retry(name, tries=4):
    import time
    for k in range(tries):
        try:
            return get_dataset(name)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3)


def eval_dataset(pipe, name):
    ds = _get_dataset_retry(name); H = ds.metadata.prediction_length
    freq = str(ds.metadata.freq)[0].upper()
    ctx, tgt, shift = [], [], []
    for i, s in enumerate(ds.test):
        if i >= MAX_SERIES: break
        y = np.asarray(s["target"], np.float32); y = y[np.isfinite(y)]
        if len(y) <= 2*H+10: continue
        c, t = y[:-H], y[-H:]; tail = c[-max(H, 20):]
        sc = max(np.std(c), 0.01*(abs(np.mean(c))+1e-6))
        if np.std(c) < 1e-6*(abs(np.mean(c))+1e-6): continue
        ctx.append(c); tgt.append(t); shift.append(abs(t.mean()-tail.mean())/sc)
    if not ctx: return None
    los, meds, his = [], [], []
    for i in range(0, len(ctx), 16):
        chunk = [torch.tensor(c[-MAXCTX:]) for c in ctx[i:i+16]]
        f = pipe.predict(chunk, prediction_length=H, num_samples=NSAMP).cpu().numpy()  # [b,S,H]
        los.append(np.quantile(f, 0.05, axis=1)); meds.append(np.quantile(f, 0.5, axis=1))
        his.append(np.quantile(f, 0.95, axis=1)); del f
    lo, med, hi = np.concatenate(los), np.concatenate(meds), np.concatenate(his)
    rows = []
    for b, t in enumerate(tgt):
        scale = np.std(ctx[b]) + 1e-8
        rows.append((shift[b],
                     float(((t >= lo[b]) & (t <= hi[b])).mean()),
                     float(np.mean(hi[b]-lo[b])/scale),
                     float(np.mean(np.abs(med[b]-t))/scale)))
    a = np.array(rows)
    return a, freq


def run_group(pipe, names):
    arrs, freqs = [], []
    for n in names:
        try:
            r = eval_dataset(pipe, n)
            if r is not None:
                a, fr = r
                print(f"    {n} ({fr}): {len(a)} series  cov={a[:,1].mean()*100:.1f}%  sMAE={a[:,3].mean():.3f}")
                arrs.append(a); freqs.append(np.full(len(a), fr))
        except Exception as e:
            print(f"    {n}: SKIP ({type(e).__name__}: {str(e)[:50]})")
    if not arrs: return None, None
    return np.vstack(arrs), np.concatenate(freqs)


def stats(a):
    return a[:,1].mean()*100, a[:,2].mean(), a[:,3].mean(), len(a)


def main():
    print(f"device={DEVICE} model=chronos-t5-small (sampling) true 90%\n"
          f"LEAKING(Benchmark I)={LEAKING}\nNONLEAKING(Benchmark II)={NONLEAKING}\n")
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small", device_map=DEVICE, torch_dtype=torch.float32)
    print("  [leaking]");     lk, lkf = run_group(pipe, LEAKING)
    print("  [non-leaking]"); fr, frf = run_group(pipe, NONLEAKING)
    if lk is None or fr is None:
        print("MISSING GROUP."); return

    thr = np.median(np.concatenate([lk[:,0], fr[:,0]]))
    def report(tag, a, f, mask):
        c, w, m, n = stats(a[mask])
        print(f"  {tag:>12}  n={n:4d}  cov={c:5.1f}%  sWidth={w:.3f}  sMAE={m:.3f}")
        return a[mask]
    print(f"\nshift median = {thr:.3f}")
    print("\n--- ALL series ---")
    report("LEAKING", lk, lkf, np.ones(len(lk), bool)); report("NON-LEAKING", fr, frf, np.ones(len(fr), bool))
    print("\n--- LOW-SHIFT subset (shift controlled) ---")
    lkl = report("LEAKING", lk, lkf, lk[:,0] <= thr); frl = report("NON-LEAKING", fr, frf, fr[:,0] <= thr)
    print("\n--- HOURLY-only, LOW-SHIFT (frequency matched) ---")
    lkh = report("LEAKING", lk, lkf, (lk[:,0] <= thr) & (lkf == "H"))
    frh = report("NON-LEAKING", fr, frf, (fr[:,0] <= thr) & (frf == "H"))

    dcov = lkl[:,1].mean()*100 - frl[:,1].mean()*100
    dmae = frl[:,3].mean() - lkl[:,3].mean()
    print(f"\n=== leakage effect (low-shift) ===")
    print(f"  Δcoverage (leaking - non-leaking) = {dcov:+.1f} pts")
    print(f"  accuracy: leaking is {'MORE' if dmae>0 else 'LESS'} accurate (ΔsMAE={dmae:+.3f})  "
          f"[sanity: leakage should LOWER error]")
    if lkh.size and frh.size:
        print(f"  freq-matched (hourly) Δcoverage = {(lkh[:,1].mean()-frh[:,1].mean())*100:+.1f} pts")

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    ax[0].bar(["leaking", "non-leaking"], [lkl[:,1].mean()*100, frl[:,1].mean()*100], color=["#2980b9","#c0392b"])
    ax[0].axhline(90, ls="--", c="gray"); ax[0].set(ylabel="coverage (%)", title="Coverage (low-shift, 90%)", ylim=(0,100))
    ax[1].bar(["leaking","non-leaking"], [lkl[:,3].mean(), frl[:,3].mean()], color=["#2980b9","#c0392b"])
    ax[1].set(ylabel="scaled MAE", title="Accuracy (low-shift; lower=better)")
    fig.suptitle("Leakage and frozen-TSFM reliability (Chronos-T5, verified train/zero-shot split)")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_leakage.png"); fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {p}")


if __name__ == "__main__":
    main()
