"""planned test of the noise lead (docs/plan.md, addendum 2026-12-12).

  python scripts/noise_test.py results/noise
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = range(2, 10)


def final(path, key="acc_noise01", ce=6):
    h = json.loads(Path(path).read_text())["history"]
    return next(r[key] for r in h if r["epochs_clean"] == ce)


def paired(d, s_a, s_b, key, ce):
    out = []
    for s in SEEDS:
        a, b = d / f"{s_a}_s{s}.json", d / f"{s_b}_s{s}.json"
        if a.exists() and b.exists():
            out.append((s, final(a, key, ce) - final(b, key, ce)))
    return out


def test(diffs, n_boot=10000, rng=0):
    x = np.array(diffs)
    t = stats.ttest_1samp(x, 0.0, alternative="greater")
    g = np.random.default_rng(rng)
    boot = g.choice(x, (n_boot, len(x))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return x.mean(), t.pvalue, lo, hi


def main():
    d = Path(sys.argv[1])
    pairs = paired(d, "developmental", "shuffled", "acc_noise01", 6)
    if len(pairs) < 2:
        sys.exit(f"only {len(pairs)} pairs")
    m, p, lo, hi = test([v for _, v in pairs])
    ok = m > 0 and p < 0.05 and lo > 0
    print(f"hn: developmental - shuffled, acc_noise01 at ce 6, {len(pairs)} seeds")
    print("  per seed: " + ", ".join(f"s{s} {v:+.3f}" for s, v in pairs))
    print(f"  mean {m:+.3f}, one-sided paired t p = {p:.4f}, 95% boot ci [{lo:+.3f}, {hi:+.3f}]")
    print(f"  verdict: {'supported' if ok else 'not supported'}")
    print("\nexploratory (no test):")
    for ce in (0, 2, 4):
        v = [x for _, x in paired(d, "developmental", "shuffled", "acc_noise01", ce)]
        if v:
            print(f"  dev - shuf noise at ce {ce}: mean {np.mean(v):+.3f} over {len(v)}")
    for s in ("developmental", "shuffled", "late_only", "clean"):
        v = [final(d / f"{s}_s{k}.json") for k in SEEDS if (d / f"{s}_s{k}.json").exists()]
        if v:
            print(f"  {s} acc_noise01 ce 6: mean {np.mean(v):.3f} (n {len(v)}, min {min(v):.3f}, max {max(v):.3f})")


if __name__ == "__main__":
    main()
