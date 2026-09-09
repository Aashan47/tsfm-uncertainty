"""
Seed experiment (Paper 3): does a frozen TSFM's *nominal* prediction interval
actually cover at the stated rate, zero-shot?

We take Chronos-Bolt (frozen, zero-shot) on a public GluonTS dataset, ask it for
its native 90% and 80% quantile intervals over the forecast horizon, and measure
EMPIRICAL COVERAGE (fraction of true future points inside the interval) + interval
width (MPIW). If coverage < nominal, the model's out-of-the-box uncertainty is
untrustworthy -- which is the whole premise of the paper and what conformal fixes.

100% laptop / MPS, public data, zero API cost.
"""
import os, json, warnings
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from gluonts.dataset.repository import get_dataset
from chronos import BaseChronosPipeline

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "amazon/chronos-bolt-small"     # 48M params, native quantile output
DATASET = "m4_hourly"                   # public, hourly, many series, downloads via gluonts
MAX_SERIES = 200                        # keep the seed run to ~minutes
# Chronos-Bolt is trained ONLY on quantiles {0.1,...,0.9}; requesting 0.05/0.95
# is silently clamped to 0.1/0.9 (artifact). So the widest *honest* native interval
# is 80%. A true 90% interval needs Chronos-2 (21 quantiles) or sampling Chronos.
LEVELS = {0.80: (0.10, 0.90), 0.60: (0.20, 0.80), 0.40: (0.30, 0.70)}


def main():
    print(f"device={DEVICE}  model={MODEL}  dataset={DATASET}")
    ds = get_dataset(DATASET)
    H = ds.metadata.prediction_length
    freq = ds.metadata.freq
    print(f"prediction_length(H)={H}  freq={freq}")

    pipe = BaseChronosPipeline.from_pretrained(
        MODEL, device_map=DEVICE, torch_dtype=torch.float32
    )

    q_levels = sorted({q for lo, hi in LEVELS.values() for q in (lo, hi)} | {0.5})

    # accumulators
    hits = {lvl: 0 for lvl in LEVELS}
    widths = {lvl: [] for lvl in LEVELS}
    n_points = 0
    contexts, targets = [], []

    for i, series in enumerate(ds.test):
        if i >= MAX_SERIES:
            break
        y = np.asarray(series["target"], dtype=np.float32)
        if len(y) <= H + 10:
            continue
        contexts.append(torch.tensor(y[:-H]))
        targets.append(y[-H:])

    # batched quantile prediction
    # predict_quantiles returns (quantiles[B,H,Q], mean[B,H])
    q_pred, _ = pipe.predict_quantiles(
        inputs=contexts, prediction_length=H, quantile_levels=q_levels
    )
    q_pred = q_pred.cpu().numpy()  # [B, H, Q]
    qidx = {round(q, 4): j for j, q in enumerate(q_levels)}

    for b, true in enumerate(targets):
        for lvl, (lo, hi) in LEVELS.items():
            lo_arr = q_pred[b, :, qidx[round(lo, 4)]]
            hi_arr = q_pred[b, :, qidx[round(hi, 4)]]
            inside = (true >= lo_arr) & (true <= hi_arr)
            hits[lvl] += int(inside.sum())
            widths[lvl].extend((hi_arr - lo_arr).tolist())
        n_points += len(true)

    print(f"\nseries used={len(targets)}  forecast points={n_points}\n")
    print(f"{'nominal':>8} | {'empirical cov':>13} | {'gap':>7} | {'MPIW':>10}")
    print("-" * 48)
    rows = []
    for lvl in sorted(LEVELS, reverse=True):
        cov = hits[lvl] / n_points
        mpiw = float(np.mean(widths[lvl]))
        print(f"{lvl*100:7.0f}% | {cov*100:12.1f}% | {(cov-lvl)*100:+6.1f} | {mpiw:10.3f}")
        rows.append(dict(nominal=lvl, coverage=cov, gap=cov-lvl, mpiw=mpiw))
    out = dict(script="seed_coverage.py", model=MODEL, dataset=DATASET, H=int(H),
               n_series=len(targets), n_points=int(n_points), rows=rows,
               note="Deterministic: Chronos-Bolt quantile head, no sampling.")
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_coverage_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nJSON -> {dst}")


if __name__ == "__main__":
    main()
