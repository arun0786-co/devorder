# plan

this is idea 4 from ../ideas.txt ("train models in human developmental order"), cut down to the one piece that still looks open after the idea review, run at a size one shared mac can do.

## what is already known

- order vs reversed vs shuffled for infant-like visual diets is done. cai et al. (https://arxiv.org/abs/2511.14440, cvpr 2026) run grayscale-to-color and blur-to-sharp diets for self-supervised learning against reversed (REV), shuffled (SHF), first-only and other baselines. lu et al. (https://arxiv.org/abs/2507.03168) do the supervised version with acuity, contrast sensitivity and colour curves from newborn to 25 years on resnet-50, and report shape bias on the geirhos cue-conflict set.
- whether a dose-matched shuffle was run, and whether persistence was tested, is in the README table "what the two papers report".
- mixing blur, rather than ordering it, gave the robustness in jang and tong 2024 (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10915141/) and yoshihara et al. 2023 (https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2023.1047694/pdf). katzhendler and weinshall (https://arxiv.org/abs/1901.10788) dispute the original blur-first result. achille et al. (https://arxiv.org/abs/1711.08856) show long early blur leaves permanent deficits.

## hypotheses

- h1 (order): with the per-image degradation distribution held fixed, the developmental ramp gives higher cue-conflict shape bias and higher accuracy under blur, low contrast and grayscale than the dose-matched shuffle.
- h2 (persistence): whatever gap h1 finds survives a phase of clean-only training.
- h3 (dose and timing): late-only degradation (a quarter of the dose, given at the end of phase 1) does not reproduce the developmental effect. reversed does worse than shuffled.

## first experiment (the pilot)

- data: cifar-10 train (50k) and test (10k), 32 px. no imagenet.
- model: small pre-activation resnet (3 stages, widths 32/64/128, 3 blocks each).
- degradation: one level p per image, p = 0 newborn, p = 1 clean. blur sigma 2 px, contrast 0.2 and saturation 0 at p = 0, all linear in p. this is a simple abstraction, not lu et al.'s fitted curves.
- phase 1 schedules over the same transform (src/devorder/schedules.py):
  - developmental: p = t, a linear ramp over phase 1.
  - reversed: p = 1 - t.
  - shuffled: p ~ uniform(0, 1) per image. under the ramp t is uniform, so p has the same marginal distribution. same total dose, only the order differs. a test checks the quantiles match.
  - clean: p = 1.
  - late_only: clean for the first 75% of phase 1, then the ramp squeezed into the last 25%.
- phase 2: clean continuation for every schedule, same lr schedule for all, with evaluations every 2 epochs. this is the persistence test.
- metrics, before and after the clean phase: clean test accuracy; accuracy under blur sigma 1 and 2, contrast 0.3, grayscale, and gaussian noise 0.1 (noise is outside every diet); shape bias on the geirhos cue-conflict images whose shape and texture classes both map to cifar-10 (210 images); accuracy on geirhos silhouettes and edge drawings (70 each).
- size: 5 schedules x 2 seeds x (6 + 6) epochs, on mps, under the shared-machine lock.

## kill criterion

developmental minus shuffled, paired by seed, on shape bias and on blur / contrast / gray accuracy, is within seed noise. at 2 seeds that means the per-seed differences do not share a sign or are smaller than the seed-to-seed spread of shuffled. if so, the order claim is not supported at this scale: write it up as a short replication note and stop.

if the gap is clearly positive and survives the clean phase, it only confirms cai and lu. continue only if the persistence or late-only result disagrees with them.

## deliberately out of scope

- imagenet, ecoset, saycam and anything gated. no large transfers.
- the multimodal stage order (percepts, then words, then sentences). it needs saycam (irb) and cluster compute, and the lake and ren groups are on it (babycl, https://arxiv.org/abs/2606.05115).
- self-supervised training and temporal continuity (cai's TDiet).
- fitting lu et al.'s acuity, contrast sensitivity and colour curves.
- any claim about scale. cifar at 32 px with a 1.1m-parameter resnet says little about resnet-50 on imagenet.

## related

- idea review: ../ideas-review.md (idea 4, ranked last, verdict drop).
- idea 2 (illusions, shape vs texture) uses the same geirhos stimuli; see ../arcimboldo-vlm.
- GATM is the main project; this repo must not take memory from it (heavy-job lock).

## addendum 2026-12-12: planned test of the noise lead (written before any run of seeds 2 to 9)

the pilot (seeds 0, 1) showed, unplanned, that after 6 clean epochs developmental beats shuffled under gaussian noise 0.1 by +0.089 and +0.112 (docs/note.md, "exploratory, not planned"). noise is in no diet, so if real it is transfer of robustness from the order of the diet, not from seeing the corruption. this addendum tests that lead on new seeds. it does not reopen h1 to h3; their verdicts stand.

- hn (primary): at the end of phase 2 (6 clean epochs), acc_noise01 of developmental minus shuffled, paired by seed, is above zero.
- seeds: 2 to 9 (8 seeds). seeds 0 and 1 made the hypothesis and are excluded from the test.
- runs: developmental and shuffled (test); late_only and clean at the same seeds (description only, for the dose question). same code, same 6 + 6 epochs, batch 256, evaluations at 0, 2, 4, 6 clean epochs.
- device: cuda (rtx 2080 ti on ada), unlike the mps pilot. both arms of each pair run on the same device type.
- decision rule: hn is supported if the mean paired difference is above zero with a one-sided paired t-test p < 0.05 and the 95% bootstrap interval of the mean (10000 resamples of seeds) excludes zero. otherwise not supported, and the lead goes into the note as not replicated.
- if a run fails, rerun it with the same seed; if it fails again, report the pair as missing and test on the rest.
- reported without a test: the same difference at 0, 2 and 4 clean epochs; late_only and clean noise accuracy; every other metric, all labelled exploratory.
- analysis: scripts/noise_test.py, committed with this addendum.
