"""
Model-breadth diagnosis (Paper 3, §3 generalized): is the coverage-collapse-under-shift
a Chronos-Bolt quirk, or TSFM-wide? Run the SAME shift-stratified coverage diagnosis at
TRUE 90% across multiple frozen models + a classical baseline.

Models (registry; each returns quantile forecasts [B,H,Q] frozen zero-shot):
  - chronos-sampling  : amazon/chronos-t5-small, sample trajectories -> any quantile (true 90%).
  - seasonal-naive    : point = last seasonal value; interval from in-context seasonal residuals.
  - chronos-2 / moirai-2 : added if their packages import (probed at runtime).
Common protocol: contexts=y[:-H], targets=y[-H:]; scale-free shift score; coverage per
shift quintile at nominal 90%. Laptop/MPS, public data, $0 API.
"""
import os, json, warnings
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gluonts.dataset.repository import get_dataset

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DATASETS = ["m4_hourly", "tourism_monthly", "m4_weekly"]
MAX_SERIES, N_BINS, NOMINAL = 100, 5, 0.90
LEVELS = [0.05, 0.5, 0.95]           # true 90% interval
SEASON = {"H": 24, "D": 7, "W": 1, "M": 12, "Q": 4, "Y": 1}
OUT = os.path.join(os.path.dirname(__file__), "output"); os.makedirs(OUT, exist_ok=True)
# The original script set NO seed, so its published numbers came from an unseeded
# sampling run and are not exactly reproducible. SEED is added here for provenance
# only; run several seeds to see the spread. Nothing else about the run changed.
SEED = int(os.environ.get("SEED", "0"))
# Monte Carlo budget for the sampling model. The published run used 50, whose empirical
# [q05,q95] covers only 86.8% under perfect calibration. Raise it to make the nominal
# 90% line meaningful.
NSAMP = int(os.environ.get("NSAMP", "50"))

SAMPLE_CHUNK = int(os.environ.get("SAMPLE_CHUNK", "50"))


def _sample_in_chunks(predict_fn, chunk, H, nsamp):
    """Draw nsamp trajectories in SAMPLE_CHUNK-sized passes. Concatenating independent draws
    from the same predictive distribution is distributionally identical to one large draw, and
    keeps peak Metal memory flat (batch 16 x 500 OOMs on an M5 Pro)."""
    import numpy as _np
    parts, got = [], 0
    while got < nsamp:
        k = min(SAMPLE_CHUNK, nsamp - got)
        out = predict_fn(chunk, prediction_length=H, num_samples=k).cpu().numpy()  # [b,k,H]
        parts.append(out); got += k
        del out
    return _np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]



def collect(name):
    ds = get_dataset(name); H = ds.metadata.prediction_length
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
    return dict(ctx=ctx, tgt=np.stack(tgt), shift=np.array(shift), H=H, season=SEASON.get(freq, 1), name=name)


# ---------------- model registry ----------------
def load_models():
    reg = {}
    from chronos import ChronosPipeline
    cs = ChronosPipeline.from_pretrained("amazon/chronos-t5-small", device_map=DEVICE, torch_dtype=torch.float32)
    def chronos_sampling(ctx, H, levels, batch=16, maxctx=400):
        outs = []
        for i in range(0, len(ctx), batch):
            chunk = [torch.tensor(c[-maxctx:]) for c in ctx[i:i+batch]]
            f = _sample_in_chunks(cs.predict, chunk, H, NSAMP)  # [b,S,H]
            outs.append(np.stack([np.quantile(f, q, axis=1) for q in levels], axis=-1))
            del f
        return np.concatenate(outs, axis=0)  # [B,H,Q]
    reg["chronos-sampling"] = chronos_sampling

    def seasonal_naive(ctx, H, levels, season=1):
        out = []
        for c in ctx:
            m = season if season >= 1 and len(c) > season else 1
            point = np.array([c[-m + (h % m)] for h in range(H)]) if m > 1 else np.full(H, c[-1])
            resid = c[m:] - c[:-m] if len(c) > m else np.diff(c)
            qs = {q: np.quantile(resid, q) for q in levels}
            out.append(np.stack([point + qs[q] for q in levels], axis=-1))
        return np.stack(out)  # [B,H,Q]
    reg["seasonal-naive"] = seasonal_naive

    # optional: Chronos-2 (if upgraded package exposes it)
    # NOTE: the July run happened on Python 3.9, where this import no-op'd, so Chronos-2 was NOT
    # part of the experiment the paper reports. Under Python 3.13 it DOES load, which would silently
    # add an arm. Default it off so this rerun reproduces the published run; WITH_CHRONOS2=1 opts in.
    try:
        if os.environ.get("WITH_CHRONOS2", "0") != "1":
            raise ImportError("chronos-2 disabled by default; set WITH_CHRONOS2=1 to include it")
        from chronos import Chronos2Pipeline  # noqa
        c2 = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
        def chronos2(ctx, H, levels):
            q = c2.predict_quantiles([torch.tensor(c) for c in ctx], prediction_length=H, quantile_levels=levels)[0]
            return q.cpu().numpy()
        reg["chronos-2"] = chronos2
        print("  + chronos-2 loaded")
    except Exception as e:
        print(f"  (chronos-2 present in this environment but DISABLED by default; set WITH_CHRONOS2=1 to include it. {type(e).__name__})")

    # optional: Moirai-2
    try:
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module  # noqa
        print("  (moirai-2 import ok — wiring deferred; needs per-model adapter)")
    except Exception as e:
        print(f"  (moirai-2 unavailable: {type(e).__name__})")
    return reg


def coverage_by_shift(qf, tgt, shift, edges, lo_i=0, hi_i=2):
    lo, hi = qf[:, :, lo_i], qf[:, :, hi_i]
    scov = ((tgt >= lo) & (tgt <= hi)).mean(axis=1)
    binidx = np.clip(np.digitize(shift, edges[1:-1]), 0, N_BINS-1)
    return scov, binidx


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"device={DEVICE}  true {NOMINAL:.0%} interval  datasets={DATASETS}  SEED={SEED}")
    packs = [collect(n) for n in DATASETS]
    for p in packs: print(f"  {p['name']}: {len(p['ctx'])} series H={p['H']} season={p['season']}")
    reg = load_models()
    allshift = np.concatenate([p["shift"] for p in packs])
    edges = np.quantile(allshift, np.linspace(0, 1, N_BINS+1)); edges[-1] += 1e-9
    mids = [allshift[(np.digitize(allshift, edges[1:-1]) == k)].mean() for k in range(N_BINS)]

    results = {}
    jrows = {}
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"multimodel_diagnosis_results_seed{SEED}_n{NSAMP}.json")

    def dump():
        out = dict(script="multimodel_diagnosis.py", seed=SEED, nominal=NOMINAL,
                   datasets=DATASETS, max_series_per_dataset=MAX_SERIES, n_bins=N_BINS,
                   num_samples=NSAMP, quantile_levels=LEVELS,
                   with_chronos2=os.environ.get("WITH_CHRONOS2", "0") == "1",
                   shift_bin_edges=[float(x) for x in edges], models=jrows,
                   note=("STOCHASTIC: chronos-sampling draws 50 sample trajectories. The original "
                         "run set no seed, so its numbers are not exactly reproducible. "
                         "seasonal-naive is deterministic."))
        with open(dst, "w") as fh:
            json.dump(out, fh, indent=2)

    for mname, fn in reg.items():
        scovs, bins = [], []
        for p in packs:
            kw = {"season": p["season"]} if mname == "seasonal-naive" else {}
            qf = fn(p["ctx"], p["H"], LEVELS, **kw) if kw else fn(p["ctx"], p["H"], LEVELS)
            sc, bi = coverage_by_shift(qf, p["tgt"], p["shift"], edges)
            scovs.append(sc); bins.append(bi)
        sc = np.concatenate(scovs); bi = np.concatenate(bins)
        binc = [sc[bi == k].mean()*100 for k in range(N_BINS)]
        results[mname] = binc
        print(f"\n{mname}: overall {sc.mean()*100:.1f}%  | " +
              " ".join(f"b{k+1}:{binc[k]:.0f}%" for k in range(N_BINS)) +
              f"  | collapse {binc[0]-binc[-1]:+.1f}pts")
        jrows[mname] = dict(overall_coverage_pct=float(sc.mean()*100),
                            coverage_pct_by_shift_bin=[float(x) for x in binc],
                            n_per_shift_bin=[int((bi == k).sum()) for k in range(N_BINS)],
                            n_series=int(len(sc)),
                            collapse_pts=float(binc[0]-binc[-1]))
        dump()

    # figure: coverage vs shift, one line per model, at true 90%
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.axhline(NOMINAL*100, ls="--", c="gray", label="nominal 90%")
    for mname, binc in results.items():
        ax.plot(mids, binc, "o-", lw=2, label=mname)
    ax.set(xlabel="distribution shift  |Δmean|/σ(context)", ylabel="empirical coverage (%)",
           title=f"Frozen Chronos-T5 (sampling) vs seasonal-naive under shift\n"
                 f"(nominal 90%, {NSAMP} sample trajectories)",
           ylim=(30, 100))
    ax.legend(fontsize=8); fig.tight_layout()
    p = os.path.join(OUT, "fig_multimodel.png"); fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {p}")

    dump()
    print(f"JSON -> {dst}")


if __name__ == "__main__":
    main()
