# results

updated 2026-12-05.

## what ran

### tests

```
.venv/bin/python -m pytest -q
```

18 passed in about 5 s on cpu. they cover: degradation (p = 1 leaves images unchanged, p = 0 is gray, low contrast and blurred, blur keeps the mean and lowers variance, blur sigma is per image, parameters are monotone in p), the schedules (developmental and shuffled have the same marginal distribution of p, checked by quantiles; reversed mirrors developmental; late_only is clean before t = 0.75), the geirhos file name parsing and class mapping, shape bias arithmetic, the data fetch script, the model output shape, batched crop and flip, and a tiny cpu training run end to end.

### data

`scripts/get_data.py --root data` fetched cifar-10 (torchvision, md5 checked, 170 mb (163 mib) archive, 340 mib on disk with the extracted batches) and 350 geirhos stimuli (22 mb): cue-conflict, filled silhouettes and edges for the 7 classes that map to cifar-10. 210 cue-conflict images have both shape and texture in the mapped classes and differ in class; those are the shape bias probe.

### cpu smoke run (not a pilot)

the output is results/smoke/developmental_s0.json. the json records these settings; the exact command line was not logged, but it matches:

```
.venv/bin/python scripts/run_pilot.py --e1 1 --e2 2 --seeds 0 --schedules developmental --subset 512 --device cpu --out results/smoke
```

512 training images, 1 + 2 epochs. it only checks that the loop, evaluation and json output work. accuracy is at chance (clean 0.103 after phase 1, 0.158 after 2 clean epochs), so the numbers mean nothing. it took 291 s, almost all of it evaluation on the full 10k test set under 6 corruptions.

### cpu timing

```
.venv/bin/python scripts/time_step.py
```

one training step (batch 256, augment and degrade plus forward and backward, 4 threads) takes about 1.3 s on cpu (1.27 s in the first measurement, 1.32 s and 1.59 s on two reruns with other jobs on the machine); augment and degrade are about 0.03 s of that. a full 50k epoch is 195 steps, so about 4 to 5 min per epoch on cpu, and the training steps alone of the planned pilot (10 runs x 12 epochs) would be about 8 to 10 h on cpu, before evaluation. that is why the pilot has to run on mps.

### pilot (mps, 2 seeds, late_only not run)

these are pilot numbers: 2 seeds, 6 + 6 epochs, cifar-10 at 32 px, a 1.1m-parameter resnet. they say whether an effect shows up at this scale, nothing more.

two holds of the shared heavy lock, one per seed, each wrapped in `caffeinate -i`:

```
.venv/bin/python scripts/run_pilot.py --e1 6 --e2 6 --seeds 0 --out results/pilot --max-minutes 35
.venv/bin/python scripts/run_pilot.py --e1 6 --e2 6 --seeds 1 --out results/pilot --max-minutes 35
.venv/bin/python scripts/summarize.py results/pilot > results/pilot_summary.md
```

- seed 0: 13:33 to 14:09, 2154 s wall. seed 1: 14:09 to 14:50, 2456 s wall. memory free 83% and 84% at the start of each hold.
- each run took 7 to 11 min (slower than the first run's 6.6 min, other load on the machine), so the 35 min budget stopped both holds before late_only. 8 of 10 runs exist: developmental, reversed, shuffled and clean for seeds 0 and 1. late_only has not run.
- the lock: at 13:22 a lock dated 13:17 was in place, left by the sim-priors llm run, which had finished at 13:21 (its output file was written, no process left). after 15 min with no holder and no writes it was treated as stale and removed at 13:33, then taken for this run.
- per-run json in results/pilot/, tables in results/pilot_summary.md.

developmental minus shuffled, paired by seed (seed 0, seed 1), at the end of phase 1 (ce 0) and after 6 clean epochs (ce 6):

| metric | ce 0 | ce 6 |
|---|---|---|
| cue-conflict shape bias | +0.028, +0.001 | -0.044, -0.004 |
| clean acc | -0.007, -0.018 | -0.017, -0.012 |
| blur sigma 2 acc | -0.307, -0.304 | +0.009, +0.018 |
| contrast 0.3 acc | -0.277, -0.262 | -0.123, -0.092 |
| grayscale acc | +0.006, -0.010 | -0.019, -0.025 |

means over 2 seeds at ce 6: shape bias developmental 0.789, shuffled 0.813, clean 0.776, reversed 0.777. clean accuracy 0.854, 0.869, 0.890, 0.883.

the shape bias probe is small: about 137 of the 210 cue-conflict images get a shape or texture decision, so one run's shape bias has a binomial standard error of about 0.03. the shape bias differences above are all within that.

### kill criterion: triggered

- shape bias: developmental minus shuffled does not share a sign across seeds after 2 and 4 clean epochs, is negative for both seeds after 6, and the ce 0 gap (+0.028, +0.001) is within probe noise. h1 is not supported on shape bias.
- blur, contrast, gray: the gaps share a sign but in the wrong direction. right after phase 1 developmental is far worse than shuffled under blur 2 (-0.31) and contrast 0.3 (-0.27). a likely reason is recency: the ramp ends on clean images, while shuffled sees degraded images up to the last step. after 6 clean epochs the blur gap is gone (+0.01) and the contrast gap shrinks to -0.11 but stays negative for both seeds.
- so at this scale order gives no gain over a dose-matched shuffle. per docs/plan.md the order claim is not supported here; write the short replication note and stop.

### not in the plan, exploratory

gaussian noise 0.1 (outside every diet), developmental minus shuffled: +0.006, -0.021 at ce 0, then +0.089, +0.112 at ce 6 (developmental 0.608, shuffled 0.508). same sign, larger than the shuffled seed spread (0.019). this was not a planned comparison and is one of many metrics looked at, so it is a lead, not a result.

## what did not run

- late_only for both seeds (budget reached before it started), so h3 (late-only dose control) is untested.
- more than 2 seeds, longer training, any other dataset.
