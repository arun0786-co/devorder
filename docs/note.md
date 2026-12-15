# developmental order vs dose vs persistence: a small replication note

updated 2026-12-06; the addendum at the end (2026-12-12) adds a pre-registered 8-seed test whose numbers are not pilot numbers. the sections before it use pilot numbers: 2 seeds, 6 + 6 epochs, cifar-10 at 32 px, a 1.1m-parameter resnet. no new runs were made for this note; everything comes from results/pilot/ and results/pilot_summary.md (see docs/results.md for what ran).

## verdict

at this scale, training on images that go from degraded to clean (developmental order) gives no gain over the same degradation dose in shuffled order. the kill criterion in docs/plan.md triggered and the project stops here. right after the diet, a quarter of the dose given late (late_only) gives about the same numbers as the full ramp, and after 6 clean epochs late_only is back to clean. one unplanned metric, accuracy under gaussian noise, favours developmental over shuffled after the clean phase. (2026-12-12: a pre-registered 8-seed test of that lead was supported, see the addendum; the project's original question, shape bias, stays negative.)

## question

when a network is trained on blurry, low-contrast, grayscale images that sharpen over training, is any benefit from the order, or from the amount of degradation it saw? and does it last once training goes on with clean images?

the plan had three hypotheses:

- h1 (order): with the per-image degradation distribution held fixed, the developmental ramp gives higher cue-conflict shape bias and higher accuracy under blur, low contrast and grayscale than a dose-matched shuffle.
- h2 (persistence): any h1 gap survives a phase of clean-only training.
- h3 (dose and timing): late-only degradation does not reproduce the developmental effect, and reversed does worse than shuffled.

## prior work

the main claim, that a developmental visual diet helps, is published. the two closest papers:

- cai, lin, nunna, zhang, learning to see through a baby's eyes: early visual diets enable robust visual intelligence in humans and machines (cvpr 2026). https://arxiv.org/abs/2511.14440. self-supervised learning with grayscale-to-color and blur-to-sharp diets against reversed, shuffled and other baselines. their shuffled control pools data from all stages ("the same data distribution, architecture, and training duration"), so it is roughly dose-matched. their CombDiet runs the diet for the first 30% of epochs and then standard training, and beats the shuffled version at the end: one endpoint after a clean phase, not a curve over clean epochs.
- lu, thorat, cichy, kietzmann, adopting a human developmental visual diet yields robust, shape-based ai vision. https://arxiv.org/abs/2507.03168. supervised resnet-50 with acuity, contrast and colour curves from newborn to 25 years, shape bias on the geirhos cue-conflict set. their shuffled control randomises the sensitivity values in time (fig. s8, 3 seeds), and the chronological model keeps a higher shape bias. no clean-only continuation after the diet was found.

both were read from the arxiv full texts on 2026-12-05. so the dose-matched shuffle exists in both; what this note adds is an explicit persistence curve (diet, then n clean epochs, developmental vs shuffled vs late_only) in the supervised setting, at toy scale. other related work (vogelsang et al. 2018, katzhendler and weinshall 2019, jang and tong 2024, yoshihara et al. 2023, achille et al. 2019, geirhos et al. 2019) is listed with links in the README.

## setup

- data: cifar-10 train (50k) and test (10k), 32 px.
- model: pre-activation resnet, 3 stages (widths 32, 64, 128), 3 blocks each, about 1.1m parameters.
- degradation: one level p per image, p = 0 newborn, p = 1 clean. at p = 0, blur sigma 2 px, contrast 0.2, saturation 0; all linear in p. a simple abstraction, not lu et al.'s fitted curves.
- phase 1 (6 epochs), five schedules over the same transform:
  - developmental: p = t, a linear ramp over phase 1.
  - shuffled: p ~ uniform(0, 1) per image, the same marginal distribution of p as the ramp (a test checks the quantiles). only the order differs.
  - reversed: p = 1 - t.
  - clean: p = 1.
  - late_only: clean for the first 75% of phase 1, then the ramp in the last 25% (a quarter of the dose).
- phase 2 (6 epochs): clean images for every schedule, same lr schedule, evaluated after 0, 2, 4 and 6 clean epochs (ce).
- metrics: clean test accuracy; accuracy under blur sigma 1 and 2, contrast 0.3, grayscale and gaussian noise 0.1 (noise is outside every diet); shape bias on the 210 geirhos cue-conflict images whose shape and texture classes both map to cifar-10 (about 137 get a shape or texture decision, so one run's shape bias has a standard error of about 0.03, and a difference of two runs about 0.04).
- seeds 0 and 1. 10 runs on the shared mac (mps), 2026-12-05. wall times: seed 0 hold 2154 s, seed 1 hold 2456 s, late_only hold 1759 s.

## results (pilot)

### order: developmental minus shuffled, paired by seed (seed 0, seed 1)

| metric | ce 0 | ce 6 |
|---|---|---|
| cue-conflict shape bias | +0.028, +0.001 | -0.044, -0.004 |
| clean acc | -0.007, -0.018 | -0.017, -0.012 |
| blur sigma 2 acc | -0.307, -0.304 | +0.009, +0.018 |
| contrast 0.3 acc | -0.277, -0.262 | -0.123, -0.092 |
| grayscale acc | +0.006, -0.010 | -0.019, -0.025 |

- shape bias: the gap is within probe noise at every point, and its sign flips between seeds at ce 2 and ce 4. h1 is not supported.
- blur and contrast: right after the diet developmental is far worse than shuffled (-0.31 under blur 2, -0.27 under contrast 0.3). a likely reason is recency: the ramp ends on clean images, shuffled sees degraded images up to the last step. after 6 clean epochs the blur gap is gone and the contrast gap is still -0.11.
- h2 has no h1 gap to carry.

means over 2 seeds at ce 6:

| schedule | shape bias | clean acc |
|---|---|---|
| developmental | 0.789 | 0.854 |
| shuffled | 0.813 | 0.869 |
| reversed | 0.777 | 0.883 |
| late_only | 0.753 | 0.887 |
| clean | 0.776 | 0.890 |

### dose and timing: late_only

per-seed differences (seed 0, seed 1):

| metric | developmental minus late_only, ce 0 | ce 6 | late_only minus clean, ce 0 | ce 6 |
|---|---|---|---|---|
| cue-conflict shape bias | +0.002, -0.037 | +0.035, +0.038 | +0.075, +0.155 | -0.046, -0.002 |
| clean acc | -0.004, -0.033 | -0.032, -0.032 | -0.067, -0.060 | -0.005, -0.002 |
| blur sigma 2 acc | +0.029, +0.025 | +0.012, +0.036 | +0.020, +0.061 | +0.012, +0.016 |
| contrast 0.3 acc | -0.035, -0.043 | -0.093, -0.085 | -0.114, -0.108 | -0.022, +0.011 |
| grayscale acc | -0.016, -0.059 | -0.028, -0.045 | -0.053, -0.050 | -0.005, -0.004 |

- right after phase 1, late_only matches developmental: shape bias 0.830 vs 0.812 (shuffled 0.798, clean 0.715), corruption accuracies within about 0.06. the developmental profile at ce 0 is not specific to the full ramp.
- after 6 clean epochs late_only is back to clean on every metric (all within 0.05). developmental keeps a shape bias edge over late_only of +0.035 and +0.038, same sign, but within the 0.04 noise of a two-run difference.
- reversed minus shuffled shape bias is -0.281, -0.280 at ce 0 (reversed ends phase 1 on fully degraded images, clean acc 0.134) and -0.044, -0.028 at ce 6, the latter within noise. the reversed half of h3 holds weakly.
- the late_only runs do not change the kill criterion, which is defined on developmental minus shuffled only.

### exploratory, not planned: gaussian noise

accuracy under gaussian noise 0.1 (a corruption outside every diet), developmental minus shuffled: +0.006, -0.021 at ce 0; +0.089, +0.112 at ce 6 (developmental 0.608, shuffled 0.508). both seeds share the sign and the gap is larger than the shuffled seed spread (0.019). late_only at ce 6 is 0.387, close to clean (0.363), so whatever this is goes with the full dose, not the late quarter.

this comparison was not planned, it is one of many metrics looked at, and it rests on 2 seeds. it is a lead, not a result. it would need 3 or more seeds and a planned test before anything is said about it.

## limits

- 2 seeds. comparisons are sign and size checks, no significance tests.
- short training (6 + 6 epochs) and a small model on 32 px images. nothing here speaks for resnet-50 on imagenet, where cai et al. and lu et al. ran.
- one degradation level drives blur, contrast and saturation together, linear in p. other schedules or fitted developmental curves may behave differently.
- the shape bias probe is small (about 137 decided images over 7 mapped classes), so differences under about 0.04 cannot be told apart from probe noise.
- supervised training only. cai et al.'s main setting is self-supervised.
- runs shared the mac with other jobs, so wall times vary (one late_only run took 1234 s against 523 s for the other). this does not change the numbers, only the timing.

## what did not run

- more than 2 seeds, longer training, any other dataset or model size.
- a planned test of the noise lead (run on 2026-12-12, see the addendum).
- self-supervised training, temporal continuity, or lu et al.'s fitted curves (out of scope in docs/plan.md).

## addendum 2026-12-12: the noise lead, tested on 8 new seeds

the plan addendum of 2026-12-12 (docs/plan.md, commit 64cb46c, written before the runs) tested the one unplanned pilot signal: after 6 clean epochs, accuracy under gaussian noise 0.1 is higher for developmental than for shuffled. seeds 2 to 9, the same code and 6 + 6 epochs, on rtx 2080 ti (ada array job 127555, about 3 min per run). output of `scripts/noise_test.py results/noise` is in results/noise_test.txt.

**hn is supported.** developmental minus shuffled, acc_noise01 after 6 clean epochs: +0.054 on average, positive in all 8 seeds (+0.011 to +0.090), one-sided paired t p = 0.0002, 95% bootstrap interval +0.038 to +0.069. the effect is about half the pilot's +0.10 (2 seeds, mps). it grows during the clean phase: +0.012 right after the diet, +0.024, +0.051 and +0.054 after 2, 4 and 6 clean epochs.

the rest of the picture, after 6 clean epochs, means over the same 8 seeds (exploratory, no tests):

| metric | developmental | shuffled | late_only | clean | dev minus shuf (seeds > 0) |
|---|---|---|---|---|---|
| clean acc | 0.864 | 0.872 | 0.888 | 0.888 | -0.008 (2/8) |
| gaussian noise 0.1 | 0.583 | 0.529 | 0.355 | 0.322 | +0.054 (8/8) |
| blur sigma 1 | 0.470 | 0.490 | 0.330 | 0.300 | -0.020 (3/8) |
| blur sigma 2 | 0.241 | 0.231 | 0.163 | 0.156 | +0.009 (6/8) |
| contrast 0.3 | 0.575 | 0.675 | 0.656 | 0.648 | -0.100 (0/8) |
| grayscale | 0.809 | 0.819 | 0.842 | 0.839 | -0.010 (2/8) |
| cue-conflict shape bias | 0.803 | 0.783 | 0.741 | 0.748 | +0.019 (6/8) |

what this says:

- both full-dose diets are 21 to 26 points above clean training under noise, and late_only (a quarter of the dose) adds 3. late_only gets its dose only at low learning rates (at or below 0.0146), so it is not a clean dose control, and the split into dose and order is a reading, not a test. the order adds 5.4 points on top of the shuffled diet.
- the order is not a free gain. the developmental network is 10 points worse than shuffled under low contrast in every seed, which repeats the pilot's -0.11, and slightly worse on clean, gray and mild blur. one reading, not tested: shuffled keeps seeing low-contrast images until the end of the diet, the ramp stops seeing them early.
- shape bias leans toward developmental (+0.019, 6 of 8), not significant across the 8 seeds (t = 1.83, two-sided p = 0.11; not pre-registered). h1 stays not supported.
- silhouette and edge accuracy at clean epoch 6 (developmental / shuffled / late_only / clean): silhouettes 0.371 / 0.350 / 0.293 / 0.307, edges 0.504 / 0.507 / 0.518 / 0.507.

so the replication note's verdict changes in one place: at this scale, a developmental order of the same degradation dose made the network more robust to gaussian noise, the one out-of-diet corruption tested (+5.4 points, per seed +1.1 to +9.0). whether the gain grows during later clean training was not tested in this design. (wording corrected 2026-12-13 after the journal's council round.) it costs robustness to low contrast. whether it holds at larger scale, for other unseen corruptions (cifar-10-c) or with lu et al.'s fitted curves was not run.
