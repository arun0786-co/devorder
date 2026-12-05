"""run schedules x seeds, one json per run under --out. finished runs are skipped.

example (heavy on mps, see docs/results.md for the lock rules used):
  .venv/bin/python scripts/run_pilot.py --e1 6 --e2 6 --seeds 0 1 --out results/pilot
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from devorder import data as D  # noqa: E402
from devorder.schedules import SCHEDULES  # noqa: E402
from devorder.train import save_json, train_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--schedules", nargs="+", default=list(SCHEDULES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--e1", type=int, default=6)
    ap.add_argument("--e2", type=int, default=6)
    ap.add_argument("--eval-every2", type=int, default=2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--subset", type=int, default=0, help="use the first n training images (0 = all)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max-minutes", type=float, default=40.0,
                    help="do not start a new run after this many minutes")
    a = ap.parse_args()

    root = Path(a.data)
    train, test = D.load_cifar(root / "cifar10")
    if a.subset:
        train = (train[0][:a.subset], train[1][:a.subset])
    probes = {"cue_conflict": D.load_cue_conflict(root / "geirhos")}
    for kind in ("filled-silhouettes", "edges"):
        probes[kind] = D.load_shape_only(root / "geirhos", kind)
    print(f"train {len(train[0])} test {len(test[0])} cue-conflict {len(probes['cue_conflict'][0])} "
          f"device {a.device}", flush=True)

    out = Path(a.out)
    t0 = time.time()
    for seed in a.seeds:
        for s in a.schedules:
            f = out / f"{s}_s{seed}.json"
            if f.exists():
                print(f"skip {f}", flush=True)
                continue
            if (time.time() - t0) / 60 > a.max_minutes:
                print(f"time budget reached, stopping before {f}", flush=True)
                return
            r = train_run(s, seed, train, test, probes, a.device, a.e1, a.e2, bs=a.bs,
                          eval_every2=a.eval_every2, log=lambda m: print(m, flush=True))
            r["n_train"] = len(train[0])
            save_json(r, f)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
