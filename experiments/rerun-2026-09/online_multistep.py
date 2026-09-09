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
import os, math, json, warnings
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


RHO = float(os.environ.get("RHO", "0.99"))   # fixed a priori, not tuned on any reported outcome


def weighted_conformal_Q(scores, weights, alpha):
    """Weighted conformal quantile (Tibshirani et al. 2019; Barber et al. 2023).

    Barber's nonexchangeable conformal uses FIXED, data-independent weights, so it needs neither a
    density ratio nor any future information. Here the weights decay geometrically with age, which
    is the canonical choice for drift.
    """
    if len(scores) == 0:
        return float("inf")
    order = np.argsort(scores)
    sc = np.asarray(scores, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    total = w.sum() + 1.0
    cum = np.cumsum(w) / total
    idx = int(np.searchsorted(cum, 1.0 - alpha, side="left"))
    return float(sc[idx]) if idx < len(sc) else float("inf")


def qlvl(a, n):
    return None if n == 0 else min(max(math.ceil((1-a)*(n+1))/n, 0.0), 1.0)


def load(names, cap):
    """Returns (series, dataset_name_per_series, cluster_uid_per_series).

    GluonTS emits ROLLING WINDOWS as separate test entries: exchange_rate's 40 entries are 5
    windows over 8 underlying series, window-major, sharing an item_id. Treating an entry as an
    independent unit inflates the cluster count of every bootstrap below by up to 5x, so the
    cluster key is (dataset, item_id), not the entry index. Verified against ds.test: exchange_rate
    yields item_ids 0-7 repeated five times; m4_hourly yields one entry per item_id.
    """
    need = WARM + EVAL + H_FC + 2; out = []; src = []; uid = []
    for nm in names:
        try: ds = get_dataset(nm)
        except Exception: print(f"  {nm}: skip"); continue
        c = 0
        for i, s in enumerate(ds.test):
            y = np.asarray(s["target"], np.float32); y = y[np.isfinite(y)]
            if len(y) >= need and np.std(y) > 1e-6:
                out.append(y); src.append(nm)
                iid = s.get("item_id")
                uid.append(f"{nm}:{iid if iid is not None else i}")
                c += 1
            if c >= cap: break
        got = [u for u, m in zip(uid, src) if m == nm]
        print(f"  {nm}: took {c} test entries = {len(set(got))} distinct underlying series")
    return out, src, uid


def main():
    print(f"device={DEVICE} model={MODEL} H={H_FC} warm={WARM} eval={EVAL} gamma={GAMMA} target={1-ALPHA:.0%}\n")
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map=DEVICE, torch_dtype=torch.float32)
    series, src, cluster_uid = load(["exchange_rate", "m4_hourly"], cap=60)
    S = len(series); start = [len(y) - (WARM + EVAL) for y in series]
    scores = [[] for _ in range(S)]; alpha = [ALPHA]*S; Qstat = [None]*S
    # lagged bookkeeping: per series, (origin_j, scores of that block) and a queue of pending
    # alpha updates that may only be applied once the block they came from is fully in the past.
    blocks = [[] for _ in range(S)]
    alpha_lag = [ALPHA]*S
    pending = [[] for _ in range(S)]
    M = ["native", "static-split", "windowed-CQR", "nonexch-CQR (rho-decay)", "ACI",
         "windowed-CQR (leaky)", "ACI (leaky)"]
    # collect per (method): list of (drift, block_coverage, block_width)
    rec = {m: [] for m in M}
    native_src = []; native_sid = []
    for j in range(WARM + EVAL):
        ctx, blk, act, ctx_arr = [], [], [], []
        for i in range(S):
            t = start[i] + j
            if t + H_FC >= len(series[i]): continue
            ctx_i = series[i][max(0, t-MAXCTX):t]
            ctx.append(torch.tensor(ctx_i))
            ctx_arr.append(ctx_i)
            blk.append(series[i][t:t+H_FC]); act.append(i)
        if not ctx: continue
        q, _ = pipe.predict_quantiles(inputs=ctx, prediction_length=H_FC, quantile_levels=[LO,0.5,HI])
        q = q.cpu().numpy()                       # [B,H,3]
        for b, i in enumerate(act):
            lo, hi, y = q[b,:,0], q[b,:,2], blk[b]
            e = np.maximum(lo-y, y-hi)             # per-step CQR scores
            buf = np.array(scores[i][-WINDOW:]) if scores[i] else np.array([])
            # LAGGED buffer: only blocks whose last observed step precedes the current target.
            lag_scores = [v for (oj, arr) in blocks[i] if oj <= j - H_FC for v in arr]
            buf_lag = np.array(lag_scores[-WINDOW:]) if lag_scores else np.array([])
            # release any alpha updates that are now legitimately observable
            for (apply_at, cv) in [pu for pu in pending[i] if pu[0] <= j]:
                alpha_lag[i] = min(max(alpha_lag[i] + GAMMA*(ALPHA - (1.0-cv)), 1e-3), 1.0)
            pending[i] = [pu for pu in pending[i] if pu[0] > j]
            c_i = ctx_arr[b]
            tail = c_i[-max(H_FC, 20):]
            # same scale-free score as shift_coverage_ci.py: sigma of the FULL context, with the
            # same relative floor, not the s.d. of the tail window.
            scale = max(float(np.std(c_i)), 0.01 * (abs(float(np.mean(c_i))) + 1e-6))
            drift = abs(float(y.mean()) - float(tail.mean())) / scale
            if j == WARM and scores[i]:
                Qstat[i] = float(np.quantile(scores[i], qlvl(ALPHA,len(scores[i])), method="higher"))
            if j >= WARM:
                # native
                rec["native"].append((drift, float(((y>=lo)&(y<=hi)).mean()), float((hi-lo).mean()), i, j))
                native_src.append(src[i]); native_sid.append(i)
                # static
                if Qstat[i] is not None:
                    Q = Qstat[i]
                    rec["static-split"].append((drift, float(((y>=lo-Q)&(y<=hi+Q)).mean()), float((hi-lo).mean()+2*Q), i, j))
                # --- LEAK-FREE arms: buffer and alpha both lagged by H_FC ---
                if buf_lag.size:
                    Qw = float(np.quantile(buf_lag, qlvl(ALPHA, buf_lag.size), method="higher"))
                    rec["windowed-CQR"].append((drift, float(((y >= lo-Qw) & (y <= hi+Qw)).mean()),
                                                float((hi-lo).mean() + 2*Qw), i, j))
                    # Barber et al. 2023: fixed geometric decay by age over the SAME lagged buffer.
                    age = np.arange(buf_lag.size)[::-1]          # 0 = most recent
                    wts = RHO ** age
                    Qne = weighted_conformal_Q(buf_lag, wts, ALPHA)
                    if np.isfinite(Qne):
                        rec["nonexch-CQR (rho-decay)"].append(
                            (drift, float(((y >= lo-Qne) & (y <= hi+Qne)).mean()),
                             float((hi-lo).mean() + 2*Qne), i, j))
                    atl = min(max(alpha_lag[i], 1e-3), 1.0)
                    Ql = float(np.quantile(buf_lag, qlvl(atl, buf_lag.size), method="higher"))
                    covl = float(((y >= lo-Ql) & (y <= hi+Ql)).mean())
                    rec["ACI"].append((drift, covl, float((hi-lo).mean() + 2*Ql), i, j))
                    # this block's coverage only becomes observable H_FC origins from now
                    pending[i].append((j + H_FC, covl))
                # --- LEAKY variants, retained to show the size of the lookahead ---
                if buf.size:
                    Qw2 = float(np.quantile(buf, qlvl(ALPHA, buf.size), method="higher"))
                    rec["windowed-CQR (leaky)"].append((drift, float(((y >= lo-Qw2) & (y <= hi+Qw2)).mean()),
                                                        float((hi-lo).mean() + 2*Qw2), i, j))
                    at = min(max(alpha[i],1e-3),1.0)
                    Qa = float(np.quantile(buf, qlvl(at,buf.size), method="higher"))
                    cov = float(((y>=lo-Qa)&(y<=hi+Qa)).mean())
                    rec["ACI (leaky)"].append((drift, cov, float((hi-lo).mean()+2*Qa), i, j))
                    alpha[i] = min(max(alpha[i] + GAMMA*(ALPHA - (1.0-cov)), 1e-3), 1.0)
            scores[i].extend(e.tolist())
            blocks[i].append((j, e.tolist()))

    # ---- report: marginal + drift-stratified coverage ----
    base = np.nanmean([r[2] for r in rec["native"]])
    natw0 = {(int(r[3]), int(r[4])): r[2] for r in rec["native"]}
    dvals = np.array([r[0] for r in rec["native"]])
    edges = np.quantile(dvals, [0, .5, .8, .95, 1.0]); edges[-1] += 1e-9
    labels = ["low", "mid", "high", "extreme"]
    print(f"pooled origins: native={len(rec['native'])}. Target {1-ALPHA:.0%}.\n")
    print(f"{'method':>13} | {'marg cov':>8} | {'width':>6} | " + " | ".join(f"{l:>8}" for l in labels))
    print("-"*70)
    fig, ax = plt.subplots(figsize=(6.8,4.3)); col={"native":"#c0392b","static-split":"#e67e22","windowed-CQR":"#8e44ad","nonexch-CQR (rho-decay)":"#16a085","ACI":"#27ae60",
         "windowed-CQR (leaky)":"#b39ddb","ACI (leaky)":"#a5d6a7"}
    mids = [dvals[(np.digitize(dvals,edges[1:-1])==k)].mean() for k in range(4)]
    ax.axhline((1-ALPHA)*100, ls="--", c="gray", label="nominal 80%")
    jrows = {}
    for m in M:
        arr = np.array(rec[m], dtype=float); d, c, w = arr[:,0], arr[:,1], arr[:,2]
        marg = np.nanmean(c)*100
        # PER-ORIGIN ratio against the same origin's native width, summarised by the median. A ratio
        # of pooled raw widths is meaningless here: mean native width is 0.018 on exchange_rate and
        # 1693 on m4_hourly, a factor of ~93,000, so the pooled ratio reports m4_hourly alone.
        keym = {(int(r[3]), int(r[4])): r[2] for r in rec[m]}
        rat = np.array([keym[k] / natw0[k] for k in keym if k in natw0 and natw0[k] > 0])
        wid = float(np.median(rat)) if rat.size else float("nan")
        binc, binn = [], []
        for k in range(4):
            sel = np.digitize(d, edges[1:-1])==k
            binc.append(np.nanmean(c[sel])*100 if sel.any() else np.nan)
            binn.append(int(sel.sum()))
        print(f"{m:>13} | {marg:7.1f}% | {wid:5.2f}x | " + " | ".join(f"{b:7.1f}%" for b in binc))
        binw = []
        kb = {(int(r[3]), int(r[4])): min(int(np.digitize(r[0], edges[1:-1])), 3) for r in rec[m]}
        for k in range(4):
            rr = [keym[q] / natw0[q] for q in keym
                  if q in natw0 and natw0[q] > 0 and kb.get(q) == k]
            binw.append(float(np.median(rr)) if rr else float('nan'))
        jrows[m] = dict(marginal_coverage_pct=float(marg), width_ratio_vs_native=float(wid),
                        coverage_pct_by_drift_bin=[float(x) for x in binc],
                        width_ratio_by_drift_bin=binw,
                        n_origins_by_drift_bin=binn, n_origins=int(len(arr)))
        ax.plot(mids, binc, "o-", lw=2, c=col[m], label=m)
    ns = np.array(native_src); sid = np.array(native_sid)
    comp = {}; streams = {}
    for k in range(4):
        sel = np.digitize(dvals, edges[1:-1]) == k
        comp[labels[k]] = {nm: int((ns[sel] == nm).sum()) for nm in sorted(set(native_src))}
        ents = set(sid[sel].tolist())
        cls = {cluster_uid[u] for u in ents}
        streams[labels[k]] = {"n_test_entries": int(len(ents)),
                              "n_distinct_underlying_series": int(len(cls)),
                              "by_dataset_entries": {nm: int(len({u for u in ents if src[u] == nm}))
                                                     for nm in sorted(set(native_src))},
                              "by_dataset_series": {nm: int(len({cluster_uid[u] for u in ents
                                                                 if src[u] == nm}))
                                                    for nm in sorted(set(native_src))}}
    print("distinct streams per drift bin:", streams)
    # Deposit the per-origin records so every interval below is recomputable without rerunning the
    # model. Columns: drift score, block coverage, block mean width, test-entry index, origin.
    npz = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "online_multistep_per_origin.npz")
    np.savez_compressed(npz,
                        cluster_uid=np.array(cluster_uid, dtype=object),
                        src=np.array(src, dtype=object),
                        bin_edges=np.asarray(edges, dtype=float),
                        **{f"rec::{m}": np.asarray(rec[m], dtype=float) for m in M})
    print(f"per-origin records -> {npz}")
    print("\ndataset composition of each drift bin:", comp)
    # B3: paired, stream-clustered bootstrap of (scheme - native) inside each drift bin.
    # The origins overlap in 11 of 12 steps and come from few streams, so resampling origins would
    # badly understate the error. Resample STREAMS with replacement, keep every origin of a drawn
    # stream, and pair on (stream, origin) so the same forecasts are compared.
    nat_map = {(int(r[3]), int(r[4])): r[1] for r in rec["native"]}
    nat_bin = {(int(r[3]), int(r[4])): int(np.digitize(r[0], edges[1:-1])) for r in rec["native"]}
    def paired_vs(ref_map, ref_bin, arms, n_boot=2000, pct=(2.5, 97.5), seed=0,
                  bins_idx=(0, 1, 2, 3)):
        out = {}
        for ai, m in enumerate(arms):
            rng_local = np.random.default_rng(seed + 1000 * (ai + 1))
            per_stream = {}
            for r in rec[m]:
                key = (int(r[3]), int(r[4]))
                if key not in ref_map:
                    continue
                b = min(ref_bin[key], 3)
                per_stream.setdefault(b, {}).setdefault(cluster_uid[key[0]], []).append(
                    r[1] - ref_map[key])
            om = {}
            for b in bins_idx:
                sm = per_stream.get(b, {})
                if len(sm) < 2:
                    om[labels[b]] = None; continue
                ids = list(sm)
                obs = float(np.mean([v for k in ids for v in sm[k]]) * 100)
                vals = [np.asarray(sm[k], dtype=float) for k in ids]
                lens = np.array([len(v) for v in vals]); flat = np.concatenate(vals)
                starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
                draws = np.empty(n_boot)
                for t in range(n_boot):
                    pick = rng_local.integers(0, len(ids), size=len(ids))
                    idxs = np.concatenate([np.arange(starts[q], starts[q] + lens[q]) for q in pick])
                    draws[t] = flat[idxs].mean() * 100
                lo_c, hi_c = np.percentile(draws, list(pct))
                om[labels[b]] = {"diff_pts": obs, "ci95": [float(lo_c), float(hi_c)],
                                 "n_boot": int(n_boot), "percentiles": list(pct),
                                 "n_streams": len(ids),
                                 "excludes_zero": bool(lo_c > 0 or hi_c < 0)}
            out[m] = om
        return out

    paired = {}
    for _ai, m in enumerate(M):
        if m == "native":
            continue
        rng = np.random.default_rng(500 + 37 * _ai)   # per-arm stream: adding an arm cannot move others
        per_stream = {}
        for r in rec[m]:
            key = (int(r[3]), int(r[4]))
            if key not in nat_map:
                continue
            b = min(nat_bin[key], 3)
            per_stream.setdefault(b, {}).setdefault(cluster_uid[key[0]], []).append(
                r[1] - nat_map[key])
        out_m = {}
        for b in range(4):
            sm = per_stream.get(b, {})
            if len(sm) < 2:
                out_m[labels[b]] = None; continue
            ids = list(sm)
            obs = float(np.mean([v for k in ids for v in sm[k]]) * 100)
            draws = []
            for _ in range(2000):
                pick = rng.choice(len(ids), size=len(ids), replace=True)
                vals = [v for pi in pick for v in sm[ids[pi]]]
                draws.append(np.mean(vals) * 100)
            lo_ci, hi_ci = np.percentile(draws, [2.5, 97.5])
            out_m[labels[b]] = {"diff_pts": obs, "ci95": [float(lo_ci), float(hi_ci)],
                                "n_streams": len(ids),
                                "n_origins": int(sum(len(v) for v in sm.values())),
                                "excludes_zero": bool(lo_ci > 0 or hi_ci < 0)}
        paired[m] = out_m
    # direct ACI vs windowed-CQR: the contrast that actually attributes the lift
    win_map = {(int(r[3]), int(r[4])): r[1] for r in rec["windowed-CQR"]}
    aci_vs_win = paired_vs(win_map, nat_bin, ["ACI"], seed=77)
    # Bonferroni over the WHOLE family this paper reports: 6 arms x 4 bins vs native (24) plus the
    # 4 ACI-vs-window bins = 28 intervals. alpha* = 0.05/28 needs the 0.0893/99.9107 percentiles,
    # which 2,000 resamples cannot resolve, so this one is run at 200,000.
    NFAM = 28
    pl = 100.0 * (0.05 / NFAM) / 2.0
    aci_vs_win_bonf = paired_vs(win_map, nat_bin, ["ACI"], n_boot=200000,
                                pct=(pl, 100.0 - pl), seed=77)
    # Same adjustment applied to the deployable arms vs native, so the paper's negative bound in
    # the extreme bin can be quoted adjusted rather than raw.
    arms_bonf = paired_vs(nat_map, nat_bin,
                          ["static-split", "windowed-CQR", "nonexch-CQR (rho-decay)", "ACI"],
                          n_boot=200000, pct=(pl, 100.0 - pl), seed=78, bins_idx=(3,))
    print(f"\nARMS vs native, Bonferroni over {NFAM} intervals (200k resamples), extreme bin:")
    for m, v in arms_bonf.items():
        e = v.get("extreme")
        if e:
            print(f"  {m:26} {e['diff_pts']:+6.2f} adjusted CI [{e['ci95'][0]:+6.2f},"
                  f" {e['ci95'][1]:+6.2f}]  excludes 0: {e['excludes_zero']}")

    # The extreme bin is 53 m4_hourly clusters and 2 exchange_rate clusters, so the cluster
    # bootstrap carries no between-dataset variance. Decompose the two headline contrasts by
    # dataset, and re-run the primary one on the m4_hourly clusters alone, so the paper can state
    # claim (3) at the unit the clustering actually supports.
    def decompose(arm, ref_map, label):
        out = {}
        for r in rec[arm]:
            key = (int(r[3]), int(r[4]))
            if key not in ref_map or min(nat_bin[key], 3) != 3:
                continue
            ds = src[key[0]]
            out.setdefault(ds, {"diffs": [], "clusters": set()})
            out[ds]["diffs"].append(r[1] - ref_map[key])
            out[ds]["clusters"].add(cluster_uid[key[0]])
        res = {d: {"diff_pts": float(np.mean(v["diffs"]) * 100),
                   "n_clusters": len(v["clusters"]), "n_origins": len(v["diffs"])}
               for d, v in out.items()}
        print(f"\n{label}, extreme bin, BY DATASET:")
        for d, v in sorted(res.items()):
            print(f"  {d:16} clusters={v['n_clusters']:3d} origins={v['n_origins']:4d} "
                  f"effect={v['diff_pts']:+6.2f}")
        return res
    decomp = {"ACI_minus_window": decompose("ACI", win_map, "ACI - windowed-CQR"),
              "ACI_minus_native": decompose("ACI", nat_map, "ACI - native")}

    # primary contrast restricted to the single dataset that supplies 53 of the 55 clusters
    m4_keys = {k for k in win_map if src[k[0]] == "m4_hourly"}
    win_m4 = {k: v for k, v in win_map.items() if k in m4_keys}
    aci_vs_win_m4 = paired_vs(win_m4, nat_bin, ["ACI"], n_boot=200000,
                              pct=(pl, 100.0 - pl), seed=91, bins_idx=(3,))
    em4 = aci_vs_win_m4["ACI"].get("extreme")
    if em4:
        print(f"\nPRIMARY CONTRAST on m4_hourly clusters ONLY, Bonferroni-{NFAM}: "
              f"{em4['diff_pts']:+.2f} adjusted CI [{em4['ci95'][0]:+.2f}, {em4['ci95'][1]:+.2f}]"
              f"  clusters={em4['n_streams']}  excludes 0: {em4['excludes_zero']}")

    # leave-one-cluster-out on the primary contrast: does any single series carry it?
    per_cl = {}
    for r in rec["ACI"]:
        key = (int(r[3]), int(r[4]))
        if key in win_map and min(nat_bin[key], 3) == 3:
            per_cl.setdefault(cluster_uid[key[0]], []).append(r[1] - win_map[key])
    allv = [v for vs in per_cl.values() for v in vs]
    loo = []
    for c in per_cl:
        rest = [v for k, vs in per_cl.items() if k != c for v in vs]
        loo.append(float(np.mean(rest) * 100))
    per_cl_m4 = {c: v for c, v in per_cl.items() if c.startswith("m4_hourly:")}
    allv_m4 = [v for vs in per_cl_m4.values() for v in vs]
    loo_m4 = [float(np.mean([v for k, vs in per_cl_m4.items() if k != c for v in vs]) * 100)
              for c in per_cl_m4]
    print(f"leave-one-cluster-out, POOLED 55-cluster contrast: full {np.mean(allv)*100:+.2f}, "
          f"range [{min(loo):+.2f}, {max(loo):+.2f}]")
    print(f"leave-one-cluster-out, m4_hourly clusters ONLY:    full {np.mean(allv_m4)*100:+.2f}, "
          f"range [{min(loo_m4):+.2f}, {max(loo_m4):+.2f}]  ({len(per_cl_m4)} clusters)")
    print("  (both are stability checks on the point estimate, NOT uncertainty intervals)")

    # Width is heavy-tailed, so the median alone understates the deployment cost. Report the shape.
    natw0_ = natw0
    print("\nWIDTH RATIO vs native, distribution per bin (median is what Table/Section 4 quote):")
    wid_dist = {}
    for m in M:
        if m == "native":
            continue
        km = {(int(r[3]), int(r[4])): r[2] for r in rec[m]}
        kbm = {(int(r[3]), int(r[4])): min(int(np.digitize(r[0], edges[1:-1])), 3) for r in rec[m]}
        wid_dist[m] = {}
        for b, lab in enumerate(labels):
            rr = np.array([km[q] / natw0_[q] for q in km
                           if q in natw0_ and natw0_[q] > 0 and kbm.get(q) == b])
            if rr.size == 0:
                continue
            wid_dist[m][lab] = {"median": float(np.median(rr)), "mean": float(rr.mean()),
                                "p75": float(np.percentile(rr, 75)),
                                "p90": float(np.percentile(rr, 90)), "max": float(rr.max())}
        if m == "ACI":
            for lab, v in wid_dist[m].items():
                print(f"  ACI {lab:8} median {v['median']:.2f}  mean {v['mean']:.2f}  "
                      f"p75 {v['p75']:.2f}  p90 {v['p90']:.2f}  max {v['max']:.1f}")

    # per-dataset width ratios both ways, so the appendix never quotes an estimator we disavow
    wid_by_ds = {}
    for m in M:
        km = {(int(r[3]), int(r[4])): r[2] for r in rec[m]}
        ks = [q for q in km if q in natw0_ and natw0_[q] > 0]
        wid_by_ds[m] = {ds: {"pooled_raw": float(np.mean([km[q] for q in ks if src[q[0]] == ds]) /
                                                 np.mean([natw0_[q] for q in ks if src[q[0]] == ds])),
                             "median_per_origin": float(np.median([km[q] / natw0_[q]
                                                                   for q in ks if src[q[0]] == ds]))}
                        for ds in sorted(set(src))}

    eb = aci_vs_win_bonf["ACI"].get("extreme")
    if eb:
        print(f"\nPRIMARY CONTRAST, Bonferroni over {NFAM} intervals (200k resamples): "
              f"{eb['diff_pts']:+.2f} pts  adjusted CI [{eb['ci95'][0]:+.2f}, {eb['ci95'][1]:+.2f}]"
              f"  excludes 0: {eb['excludes_zero']}")
    print("\nPAIRED, STREAM-CLUSTERED bootstrap of (scheme - native), 2000 resamples of streams:")
    for m, v in paired.items():
        e = v.get("extreme")
        if e:
            print(f"  {m:22} extreme bin: {e['diff_pts']:+6.1f} pts  95% CI [{e['ci95'][0]:+6.1f},"
                  f" {e['ci95'][1]:+6.1f}]  streams={e['n_streams']}  excludes 0: {e['excludes_zero']}")
    ew = aci_vs_win["ACI"].get("extreme")
    if ew:
        print(f"  {'ACI - windowed-CQR':22} extreme bin: {ew['diff_pts']:+6.1f} pts  95% CI"
              f" [{ew['ci95'][0]:+6.1f}, {ew['ci95'][1]:+6.1f}]  excludes 0: {ew['excludes_zero']}")

    out = dict(script="online_multistep.py", model=MODEL, H=H_FC, warm=WARM, eval=EVAL,
               bin_composition_by_dataset=comp,
               distinct_streams_by_bin=streams,
               paired_stream_clustered_bootstrap_vs_native=paired,
               paired_ACI_vs_windowed=aci_vs_win["ACI"],
               paired_ACI_vs_windowed_bonferroni28=aci_vs_win_bonf["ACI"],
               paired_vs_native_bonferroni28_extreme=arms_bonf,
               extreme_bin_contrasts_by_dataset=decomp,
               primary_contrast_m4_hourly_only=aci_vs_win_m4["ACI"],
               width_ratio_distribution_by_bin=wid_dist,
               width_ratio_by_dataset=wid_by_ds,
               primary_contrast_leave_one_cluster_out_m4_hourly_only={
                   "full_pts": float(np.mean(allv_m4)*100), "min_pts": float(min(loo_m4)),
                   "max_pts": float(max(loo_m4)), "n_clusters": len(per_cl_m4),
                   "note": "stability check on the point estimate, not an uncertainty interval"},
               primary_contrast_leave_one_cluster_out={"full_pts": float(np.mean(allv)*100),
                                                       "min_pts": float(min(loo)),
                                                       "max_pts": float(max(loo)),
                                                       "n_clusters": len(per_cl)},
               window=WINDOW, gamma=GAMMA, maxctx=MAXCTX, alpha=ALPHA, rho=RHO,
               datasets=["exchange_rate", "m4_hourly"], n_series=int(S),
               drift_bin_labels=labels, drift_bin_edges=[float(x) for x in edges],
               methods=jrows,
               note="Deterministic: Chronos-Bolt quantile head, no sampling, no RNG.")
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "online_multistep_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nJSON -> {dst}")
    ax.set(xlabel="per-origin realized drift  |Δmean|/σ(context)", ylabel="coverage (%)",
           title="Multi-step (H=12): with feedback lagged by H, ACI narrows but does not close\n"
                 "the gap in the most-drifted blocks (unlagged arms shown for contrast)",
           ylim=(40,100))
    ax.legend(fontsize=8); fig.tight_layout()
    p = os.path.join(OUT, "fig_online_multistep.png"); fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nfigure -> {p}")


if __name__ == "__main__":
    main()
