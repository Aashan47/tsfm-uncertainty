"""
Act-3 (multi-step): closes the loop with Act-1. Act-1 showed native MULTI-STEP intervals
UNDER-cover under regime shift. Here we roll MULTI-STEP (H=12) forecasts over drifting
series and test whether online ACI rescues that under-coverage where static conformal
cannot -- directly, at the same horizon regime as the diagnosis.

Per origin: frozen Chronos-Bolt predicts H steps; native interval + CQR wrappers.
ACI updates alpha_t per origin from realized block miscoverage (Gibbs & Candes 2021).
Stratify coverage by per-origin realized drift (low vs high) to mirror Act-1's x-axis.
Laptop/MPS, public data, $0 API.
"""
import os, math, warnings
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gluonts.dataset.repository import get_dataset
from chronos import BaseChronosPipeline

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "amazon/chronos-bolt-small"
ALPHA, LO, HI = 0.20, 0.10, 0.90
H_FC, WARM, EVAL, WINDOW, GAMMA, MAXCTX = 12, 40, 120, 250, 0.05, 500
OUT = os.path.join(os.path.dirname(__file__), "output"); os.makedirs(OUT, exist_ok=True)


def qlvl(a, n):
    return None if n == 0 else min(max(math.ceil((1-a)*(n+1))/n, 0.0), 1.0)


def load(names, cap):
    need = WARM + EVAL + H_FC + 2; out = []
    for nm in names:
        try: ds = get_dataset(nm)
        except Exception: print(f"  {nm}: skip"); continue
        c = 0
        for s in ds.test:
            y = np.asarray(s["target"], np.float32); y = y[np.isfinite(y)]
            if len(y) >= need and np.std(y) > 1e-6: out.append(y); c += 1
            if c >= cap: break
        print(f"  {nm}: took {c}")
    return out


def main():
    print(f"device={DEVICE} model={MODEL} H={H_FC} warm={WARM} eval={EVAL} gamma={GAMMA} target={1-ALPHA:.0%}\n")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)
    series = load(["exchange_rate", "m4_hourly"], cap=60)
    S = len(series); start = [len(y) - (WARM + EVAL) for y in series]
    scores = [[] for _ in range(S)]; alpha = [ALPHA]*S; Qstat = [None]*S
    M = ["native", "static-split", "ACI"]
    # collect per (method): list of (drift, block_coverage, block_width)
    rec = {m: [] for m in M}
    for j in range(WARM + EVAL):
        ctx, blk, act = [], [], []
        for i in range(S):
            t = start[i] + j
            if t + H_FC >= len(series[i]): continue
            ctx.append(torch.tensor(series[i][max(0, t-MAXCTX):t]))
            blk.append(series[i][t:t+H_FC]); act.append(i)
        if not ctx: continue
        q, _ = pipe.predict_quantiles(context=ctx, prediction_length=H_FC, quantile_levels=[LO,0.5,HI])
        q = q.cpu().numpy()                       # [B,H,3]
        for b, i in enumerate(act):
            lo, hi, y = q[b,:,0], q[b,:,2], blk[b]
            e = np.maximum(lo-y, y-hi)             # per-step CQR scores
            buf = np.array(scores[i][-WINDOW:]) if scores[i] else np.array([])
            tail = series[i][max(0, start[i]+j-max(H_FC,20)):start[i]+j]
            drift = abs(y.mean()-tail.mean())/(tail.std()+1e-8)
            if j == WARM and scores[i]:
                Qstat[i] = float(np.quantile(scores[i], qlvl(ALPHA,len(scores[i])), method="higher"))
            if j >= WARM:
                # native
                rec["native"].append((drift, float(((y>=lo)&(y<=hi)).mean()), float((hi-lo).mean())))
                # static
                if Qstat[i] is not None:
                    Q = Qstat[i]
                    rec["static-split"].append((drift, float(((y>=lo-Q)&(y<=hi+Q)).mean()), float((hi-lo).mean()+2*Q)))
                # ACI
                if buf.size:
                    at = min(max(alpha[i],0.0),1.0)
                    Qa = np.inf if at<=0 else float(np.quantile(buf, qlvl(at,buf.size), method="higher"))
                    cov = 1.0 if not np.isfinite(Qa) else float(((y>=lo-Qa)&(y<=hi+Qa)).mean())
                    rec["ACI"].append((drift, cov, (float((hi-lo).mean()+2*Qa) if np.isfinite(Qa) else np.nan)))
                    alpha[i] = alpha[i] + GAMMA*(ALPHA - (1.0-cov))
            scores[i].extend(e.tolist())

    # ---- report: marginal + drift-stratified coverage ----
    base = np.nanmean([w for _,_,w in rec["native"]])
    dvals = np.array([d for d,_,_ in rec["native"]])
    edges = np.quantile(dvals, [0, .5, .8, .95, 1.0]); edges[-1] += 1e-9
    labels = ["low", "mid", "high", "extreme"]
    print(f"pooled origins: native={len(rec['native'])}. Target {1-ALPHA:.0%}.\n")
    print(f"{'method':>13} | {'marg cov':>8} | {'width':>6} | " + " | ".join(f"{l:>8}" for l in labels))
    print("-"*70)
    fig, ax = plt.subplots(figsize=(6.8,4.3)); col={"native":"#c0392b","static-split":"#e67e22","ACI":"#27ae60"}
    mids = [dvals[(np.digitize(dvals,edges[1:-1])==k)].mean() for k in range(4)]
    ax.axhline((1-ALPHA)*100, ls="--", c="gray", label="nominal 80%")
    for m in M:
        arr = np.array(rec[m]); d, c, w = arr[:,0], arr[:,1], arr[:,2]
        marg = np.nanmean(c)*100; wid = np.nanmean(w)/base
        binc = []
        for k in range(4):
            sel = np.digitize(d, edges[1:-1])==k
            binc.append(np.nanmean(c[sel])*100 if sel.any() else np.nan)
        print(f"{m:>13} | {marg:7.1f}% | {wid:5.2f}x | " + " | ".join(f"{b:7.1f}%" for b in binc))
        ax.plot(mids, binc, "o-", lw=2, c=col[m], label=m)
    ax.set(xlabel="per-origin realized drift  |Δmean|/σ(context)", ylabel="coverage (%)",
           title="Multi-step (H=12): ACI rescues native under-coverage under drift", ylim=(40,100))
    ax.legend(fontsize=8); fig.tight_layout()
    p = os.path.join(OUT, "fig_online_multistep.png"); fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {p}")


if __name__ == "__main__":
    main()
