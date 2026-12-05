"""summarize per-run json into a markdown table and the kill-criterion numbers.

  .venv/bin/python scripts/summarize.py results/pilot > results/pilot_summary.md
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

KEYS = ("acc_clean", "acc_blur1", "acc_blur2", "acc_contrast03", "acc_gray", "acc_noise01",
        "cc_shape_bias", "acc7_filled-silhouettes", "acc7_edges")


def load(d: Path):
    runs = [json.loads(p.read_text()) for p in sorted(d.glob("*_s*.json"))]
    by = defaultdict(dict)  # (schedule, clean_epochs) -> seed -> row
    for r in runs:
        for h in r["history"]:
            by[(r["schedule"], h["epochs_clean"])][r["seed"]] = h
    return runs, by


def fmt(vals):
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{st.mean(vals):.3f} ± {st.stdev(vals):.3f}"


def main():
    d = Path(sys.argv[1])
    runs, by = load(d)
    if not runs:
        sys.exit(f"no runs in {d}")
    r0 = runs[0]
    print(f"runs: {len(runs)}, phase 1 epochs {r0['e1']}, clean phase 2 epochs {r0['e2']}, "
          f"n_train {r0.get('n_train')}, device {r0['device']}\n")
    print("mean ± sd over seeds (sd only with 2+ seeds). ce = clean epochs after phase 1.\n")
    print("| schedule | ce | seeds | " + " | ".join(KEYS) + " |")
    print("|---" * (len(KEYS) + 3) + "|")
    for (s, ce) in sorted(by, key=lambda k: (k[0], k[1])):
        rows = by[(s, ce)]
        cells = [fmt([rows[k][key] for k in sorted(rows)]) for key in KEYS]
        print(f"| {s} | {ce} | {len(rows)} | " + " | ".join(cells) + " |")
    pairs = [("developmental", "shuffled"), ("developmental", "late_only"), ("late_only", "clean")]
    for a, b in pairs:
        if not any(s == a for (s, ce) in by) or not any(s == b for (s, ce) in by):
            continue
        paired(by, a, b)


def paired(by, a, b):
    print(f"\n## {a} minus {b}, paired by seed\n")
    print(f"| ce | metric | per-seed diffs | mean | {b} seed sd |")
    print("|---|---|---|---|---|")
    ces = sorted({ce for (s, ce) in by if s == a})
    for ce in ces:
        av, bv = by.get((a, ce), {}), by.get((b, ce), {})
        seeds = sorted(set(av) & set(bv))
        if not seeds:
            continue
        for key in ("cc_shape_bias", "acc_clean", "acc_blur2", "acc_contrast03", "acc_gray"):
            diffs = [av[k][key] - bv[k][key] for k in seeds]
            sd = st.stdev([bv[k][key] for k in seeds]) if len(seeds) > 1 else float("nan")
            print(f"| {ce} | {key} | {', '.join(f'{x:+.3f}' for x in diffs)} | "
                  f"{st.mean(diffs):+.3f} | {sd:.3f} |")

if __name__ == "__main__":
    main()
