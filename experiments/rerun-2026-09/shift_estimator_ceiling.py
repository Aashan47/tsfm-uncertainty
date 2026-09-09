"""
Why the sampling model needs a large Monte Carlo budget: the empirical [q05, q95] of N sampled
trajectories does NOT attain 90% coverage, even for a perfectly calibrated forecaster.

Chronos-T5 has no quantile head, so its interval is formed as np.quantile(samples, [0.05, 0.95]).
With small N the sample quantiles are inward-biased estimates of the true 5th and 95th percentiles,
so the interval is systematically too narrow and under-covers by construction. The published runs
used N=20 (leakage_axis.py) and N=50 (multimodel_diagnosis.py), which means a large part of the
"overconfidence" those runs reported was an artifact of the estimator rather than a property of the
model.

This script measures the size of that artifact under ideal conditions: draw N samples from a
standard normal, form the empirical [q05, q95], and ask how often a fresh draw from the SAME
distribution falls inside. A perfectly calibrated forecaster is exactly this case, so whatever
shortfall appears here is a floor on the bias in any measured coverage.

This is the provenance for Appendix A of the paper. Deterministic given the seed; no model or data
required, runs in seconds.

Output: shift_estimator_ceiling_results.json + printed table.
"""
import json, os

import numpy as np

N_REPS = 400000   # 20k was too noisy: it made the curve non-monotone at large N
SEED = 7
BUDGETS = [20, 50, 100, 200, 300, 500, 1000]
LO_Q, HI_Q = 0.05, 0.95
NOMINAL = (HI_Q - LO_Q) * 100  # 90
HERE = os.path.dirname(os.path.abspath(__file__))


def expected_coverage(n, rng, reps=N_REPS, chunk=50000):
    """Coverage of the empirical [q05,q95] of n draws, against a fresh draw from the same law.

    Vectorized and chunked: at 20k replicates the Monte Carlo error (about 0.2 points) is the same
    size as the effect being measured at large N, which made the curve non-monotone.
    numpy's default 'linear' interpolation is used; the convention matters at small n and is
    recorded in the JSON.
    """
    hits, done = 0, 0
    while done < reps:
        k = min(chunk, reps - done)
        f = rng.standard_normal((k, n))
        lo = np.quantile(f, LO_Q, axis=1)
        hi = np.quantile(f, HI_Q, axis=1)
        y = rng.standard_normal(k)
        hits += int(((y >= lo) & (y <= hi)).sum())
        done += k
    return hits / reps * 100


def main():
    rng = np.random.default_rng(SEED)
    print(f"Coverage of the empirical [q{int(LO_Q*100):02d}, q{int(HI_Q*100)}] of N draws,")
    print(f"under PERFECT calibration. Nominal = {NOMINAL:.0f}%. {N_REPS} replicates, seed {SEED}.\n")
    print(f"{'N':>6} | {'expected coverage':>18} | {'shortfall (pts)':>15}")
    print("-" * 48)
    rows = []
    for n in BUDGETS:
        c = expected_coverage(n, rng)
        print(f"{n:6d} | {c:17.2f}% | {NOMINAL - c:15.2f}")
        rows.append({"num_samples": n, "expected_coverage_pct": float(c),
                     "shortfall_pts": float(NOMINAL - c)})

    out = {"script": "shift_estimator_ceiling.py", "seed": SEED, "reps": N_REPS,
           "quantile_levels": [LO_Q, HI_Q], "nominal_pct": NOMINAL, "rows": rows,
           "quantile_interpolation": "linear (numpy default)",
           "published_budgets": {"leakage_axis.py": 20, "multimodel_diagnosis.py": 50},
           "budget_used_in_paper": 500,
           "note": ("Distribution-free in the relevant sense: the inward bias of sample quantiles "
                    "at small N is a property of the estimator, not of the normal law used here. "
                    "The paper reports all Chronos-T5 results at N=500.")}
    dst = os.path.join(HERE, "shift_estimator_ceiling_results.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nJSON -> {dst}")


if __name__ == "__main__":
    main()
