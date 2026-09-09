"""
Act-3 experiment (Paper 3): the DEPLOYABLE fix. Static post-hoc conformal cannot
repair frozen-TSFM coverage under shift (conformal_fix.py). Does *online* conformal
(Adaptive Conformal Inference, Gibbs & Candes 2021, arXiv:2106.00170) recover it?

Setup: rolling 1-step-ahead forecasts with frozen Chronos-Bolt over long, genuinely
non-stationary series (exchange_rate = financial drift; + many m4_hourly for stable
coverage estimates). At each origin the model emits its native quantile interval; we
compare four wrappers, target 80%:
  1. native        — [lo,hi] as emitted.
  2. static-split  — fixed CQR width Q from a warm-up window (no adaptation).
  3. windowed-CQR  — CQR width from a TRAILING window (adapts to scale drift, fixed level).
  4. ACI           — trailing-window CQR at level (1-alpha_t); alpha_t updated online
                     alpha_{t+1} = alpha_t + gamma*(alpha - err_t). Reacts to realized
                     miscoverage -> long-run coverage holds under arbitrary drift.

Nonconformity = CQR score e = max(lo-y, y-hi). Batched across series per rolling step.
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
ALPHA, LO, HI = 0.20, 0.10, 0.90     # native 80% interval
WARMUP, EVAL, WINDOW = 100, 150, 100
GAMMA = 0.03                          # ACI learning rate
MAXCTX = 500                          # cap context length fed to the model (speed)
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def qlevel(alpha, n):
    if n == 0:
        return None
    k = min(max(math.ceil((1 - alpha) * (n + 1)) / n, 0.0), 1.0)
    return k


def load_series(names, cap):
    out = []
    need = WARMUP + EVAL + 2
    for name in names:
        try:
            ds = get_dataset(name)
        except Exception as e:
            print(f"  {name}: SKIPPED ({type(e).__name__})"); continue
        c = 0
        for s in ds.test:
            y = np.asarray(s["target"], dtype=np.float32); y = y[np.isfinite(y)]
            if len(y) >= need and np.std(y) > 1e-6:
                out.append(y); c += 1
            if c >= cap:
                break
        print(f"  {name}: took {c} series")
    return out


def main():
    print(f"device={DEVICE}  model={MODEL}  target {1-ALPHA:.0%}  "
          f"warmup={WARMUP} eval={EVAL} window={WINDOW} gamma={GAMMA}\n")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)
    series = load_series(["exchange_rate", "m4_hourly"], cap=60)
    S = len(series)
    start = [len(y) - (WARMUP + EVAL) for y in series]      # first rolling origin per series
    ROLL = WARMUP + EVAL

    # per-series state
    scores = [[] for _ in range(S)]      # trailing nonconformity scores
    alpha_t = [ALPHA] * S
    METHODS = ["native", "static-split", "windowed-CQR", "ACI"]
    cov = {m: np.zeros((S, EVAL)) for m in METHODS}          # per eval step
    wid = {m: np.zeros((S, EVAL)) for m in METHODS}
    Qstatic = [None] * S

    for j in range(ROLL):
        # build batch: context up to origin, predict the single next point
        ctxs, ys, act = [], [], []
        for i in range(S):
            t = start[i] + j
            if t + 1 >= len(series[i]):
                continue
            ctx = series[i][max(0, t - MAXCTX):t]
            ctxs.append(torch.tensor(ctx)); ys.append(float(series[i][t])); act.append(i)
        if not ctxs:
            continue
        q, _ = pipe.predict_quantiles(inputs=ctxs, prediction_length=1, quantile_levels=[LO, 0.5, HI])
        q = q.cpu().numpy()[:, 0, :]                          # [B,3]
        for b, i in enumerate(act):
            lo, hi, y = float(q[b, 0]), float(q[b, 2]), ys[b]
            e = max(lo - y, y - hi)
            buf = scores[i][-WINDOW:]
            in_eval = j >= WARMUP
            k = j - WARMUP
            # --- native ---
            if in_eval:
                cov["native"][i, k] = lo <= y <= hi; wid["native"][i, k] = hi - lo
            # --- static-split (freeze Q at end of warmup) ---
            if j == WARMUP and len(scores[i]) > 0:
                kk = qlevel(ALPHA, len(scores[i]))
                Qstatic[i] = float(np.quantile(scores[i], kk, method="higher"))
            if in_eval and Qstatic[i] is not None:
                Q = Qstatic[i]
                cov["static-split"][i, k] = (lo - Q) <= y <= (hi + Q); wid["static-split"][i, k] = (hi - lo) + 2*Q
            # --- windowed-CQR (trailing window, fixed level) ---
            if in_eval and len(buf) > 0:
                Qw = float(np.quantile(buf, qlevel(ALPHA, len(buf)), method="higher"))
                cov["windowed-CQR"][i, k] = (lo - Qw) <= y <= (hi + Qw); wid["windowed-CQR"][i, k] = (hi - lo) + 2*Qw
            # --- ACI (trailing window at level 1-alpha_t; update alpha_t) ---
            if in_eval and len(buf) > 0:
                at = min(max(alpha_t[i], 0.0), 1.0)
                if at <= 0:
                    covered = True; Qa = np.inf
                else:
                    Qa = float(np.quantile(buf, qlevel(at, len(buf)), method="higher"))
                    covered = (lo - Qa) <= y <= (hi + Qa)
                cov["ACI"][i, k] = covered
                wid["ACI"][i, k] = (hi - lo) + 2*Qa if np.isfinite(Qa) else np.nan
                err = 0.0 if covered else 1.0
                alpha_t[i] = alpha_t[i] + GAMMA * (ALPHA - err)
            scores[i].append(e)

    # ---- local (conditional) coverage deviation: the metric where ACI's guarantee shows ----
    def local_dev(arr, w=30):
        """mean_t | rolling_cov_t - target | per series, averaged over series (%)."""
        devs = []
        for i in range(arr.shape[0]):
            row = arr[i]
            if np.all(np.isnan(row)):
                continue
            rc = np.convolve(np.nan_to_num(row, nan=0.0), np.ones(w)/w, mode="valid")
            devs.append(np.mean(np.abs(rc - (1-ALPHA))) * 100)
        return float(np.mean(devs))

    # ---- report ----
    print(f"\npooled {S} series x {EVAL} eval steps. Target coverage {1-ALPHA:.0%}.")
    print("local-dev = mean |rolling(30) coverage - 80%| per series (lower=better conditional validity)\n")
    print(f"{'method':>14} | {'marg cov':>9} | {'|marg-80|':>9} | {'local-dev':>9} | {'width':>7}")
    print("-" * 62)
    base = np.nanmean(wid["native"])
    jrows = {}
    for m in METHODS:
        c = np.nanmean(cov[m]) * 100
        w = np.nanmean(wid[m]) / base
        ld = local_dev(cov[m])
        print(f"{m:>14} | {c:8.1f}% | {abs(c-80):8.1f} | {ld:8.1f} | {w:6.2f}x")
        jrows[m] = dict(marginal_coverage_pct=float(c), abs_gap_from_target=float(abs(c-80)),
                        local_deviation=float(ld), width_ratio_vs_native=float(w))
    out = dict(script="online_conformal.py", model=MODEL, alpha=ALPHA, warmup=WARMUP,
               eval=EVAL, window=WINDOW, gamma=GAMMA, maxctx=MAXCTX,
               datasets=["exchange_rate", "m4_hourly"], n_series=int(S),
               eval_steps_per_series=int(EVAL), local_dev_window=30, methods=jrows,
               note=("Deterministic: Chronos-Bolt quantile head, 1-step rolling, no sampling, "
                     "no RNG. local-dev = mean |rolling(30) coverage - 80%| per series."))
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "online_conformal_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nJSON -> {dst}")

    # ---- rolling-coverage figure (sliding window over eval steps, pooled) ----
    def roll_cov(arr, w=30):
        m = np.nanmean(arr, axis=0)            # avg across series per eval step
        return np.convolve(m, np.ones(w)/w, mode="valid")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhline((1-ALPHA)*100, ls="--", c="gray", label="nominal 80%")
    col = {"native": "#c0392b", "static-split": "#e67e22", "windowed-CQR": "#8e44ad", "ACI": "#27ae60"}
    for m in METHODS:
        rc = roll_cov(cov[m]) * 100
        ax.plot(np.arange(len(rc)), rc, lw=2, c=col[m], label=m)
    ax.set(xlabel="eval step (rolling origin over drifting series)",
           ylabel="rolling coverage (30-step window, %)",
           title="Online conformal (ACI) holds 80% under drift; native + static do not",
           ylim=(40, 100))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    pth = os.path.join(OUT, "fig_online_aci.png")
    fig.savefig(pth, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {pth}")

    # ---- single drifting series: static fails locally, ACI tracks ----
    # pick the exchange_rate series (loaded first) with the largest eval-window drift
    n_exch = min(40, S)
    def drift_of(i):
        seg = series[i][start[i] + WARMUP: start[i] + WARMUP + EVAL]
        h = len(seg) // 2
        return abs(seg[h:].mean() - seg[:h].mean()) / (seg.std() + 1e-8)
    istar = max(range(n_exch), key=drift_of)
    seg = series[istar][start[istar] + WARMUP: start[istar] + WARMUP + EVAL]
    def rc1(arr, w=30):
        return np.convolve(np.nan_to_num(arr, nan=0.0), np.ones(w)/w, mode="valid") * 100
    fig2, (a0, a1) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 1.4]})
    a0.plot(seg, c="#34495e", lw=1); a0.set(ylabel="series value",
            title=f"Single drifting series (exchange_rate #{istar}): local coverage")
    x = np.arange(len(rc1(cov["native"][istar])))
    a1.axhline((1-ALPHA)*100, ls="--", c="gray", label="nominal 80%")
    for m in ["native", "static-split", "ACI"]:
        a1.plot(x, rc1(cov[m][istar]), lw=2, c=col[m], label=m)
    a1.set(xlabel="eval step", ylabel="rolling coverage (%)", ylim=(0, 105))
    a1.legend(fontsize=8, ncol=2)
    fig2.tight_layout()
    pth2 = os.path.join(OUT, "fig_online_single.png")
    fig2.savefig(pth2, dpi=150, bbox_inches="tight")
    print(f"figure -> {pth2}")


if __name__ == "__main__":
    main()
