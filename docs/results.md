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

## what did not run, and why

the pilot (5 schedules x 2 seeds x (6 + 6) epochs on mps) has **not** run. no pilot numbers exist yet.

on this shared mac a run on mps needs the heavy-job lock (`mkdir .../scratchpad/heavy.lock`). the lock directory was created at 05:07 by another project's run (lookmap) whose process is gone; its own status file says it was left behind with no process holding it. the wrapper below waited for it from 10:02 to 11:53 (over the 90 min limit) and never got it; the wait was then stopped. the lock was not removed by this repo, because it belongs to another job and the rule is to wait, not to break it.

wrapper used (kept outside the repo, in the session scratchpad):

```
devorder_heavy.sh <log> --e1 6 --e2 6 --seeds 0 --out results/pilot --max-minutes 35
```

it checks `memory_pressure` (needs over 35% free), takes the lock with mkdir, retries every 60 s for up to 90 min, runs `scripts/run_pilot.py`, and removes the lock on exit.

## how to run the pilot once the lock is free

two lock holds, one per seed, each estimated well under 45 min on mps (not measured yet):

```
.venv/bin/python scripts/run_pilot.py --e1 6 --e2 6 --seeds 0 --out results/pilot --max-minutes 35
.venv/bin/python scripts/run_pilot.py --e1 6 --e2 6 --seeds 1 --out results/pilot --max-minutes 35
.venv/bin/python scripts/summarize.py results/pilot > results/pilot_summary.md
```

finished runs are skipped, so a stopped hold can be resumed. the per-run json files are small (a few kb) and can be committed.
