# devorder

## verdict

at toy scale (cifar-10, 32 px, a 1.1m-parameter resnet, 2 seeds, pilot only), developmental order gives no gain over the same degradation dose in shuffled order. the kill criterion triggered and the project stops. developmental minus dose-matched shuffled shape bias is within probe noise (+0.028, +0.001 right after the diet; -0.044, -0.004 after 6 clean epochs), and developmental is worse under blur and low contrast right after the diet. a quarter of the dose given late (late_only) matches the full ramp right after the diet and is back to clean after 6 clean epochs. one unplanned pilot metric, accuracy under gaussian noise after the clean phase, was then tested on 8 new seeds with a plan written before the runs (2026-12-12): developmental minus shuffled is +0.054, positive in all 8 seeds (one-sided paired t p = 0.0002), but developmental is also 0.100 worse under low contrast in every seed. see the addendum in docs/note.md. the write-up is docs/note.md.

a small replication note: when a network is trained on blurry, low-contrast, grayscale images that sharpen over training ("developmental order"), is the benefit from the order, or just from the amount of degradation it saw? and does it last once training goes on with clean images?

this is not a new question. the main claim, that developmental order helps, was published in 2025-2026 (see below). this repo only tests the order vs dose vs persistence split at toy scale (cifar-10, 32 px, a 1.1m-parameter resnet) on one shared laptop.

## why

curriculum-from-infancy papers compare a developmental schedule with reversed and shuffled ones. if the shuffled control does not see exactly the same per-image degradation distribution, "order" and "dose" are confounded. and if the gain vanishes after a few epochs of normal training, it is a training trick, not a lasting inductive bias in the critical-period sense (achille et al.).

## closest prior work

- cai, lin, nunna, zhang, learning to see through a baby's eyes: early visual diets enable robust visual intelligence in humans and machines (cvpr 2026). https://arxiv.org/abs/2511.14440, poster https://cvpr.thecvf.com/virtual/2026/poster/38955
- lu, thorat, cichy, kietzmann, adopting a human developmental visual diet yields robust, shape-based ai vision. https://arxiv.org/abs/2507.03168 (a journal version is reported but not confirmed here, so cite the arxiv)
- sheybani et al., curriculum learning with infant egocentric videos (neurips 2023). https://papers.neurips.cc/paper_files/paper/2023/file/a9ad92a81748a31ef6f2ef68d775da46-Paper-Conference.pdf
- vogelsang et al., potential downside of high initial visual acuity (pnas 2018). https://pmc.ncbi.nlm.nih.gov/articles/PMC6217435
- katzhendler and weinshall, blurred images lead to bad local minima (2019), a critique of the above. https://arxiv.org/abs/1901.10788
- jang and tong, improved modeling of human vision by incorporating robustness to blur in cnns (nat. comm. 2024): mixing blurred and clear images, not ordering them. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10915141/
- yoshihara, fukiage, nishida (frontiers in psychology 2023): mixed blur training, not blur-to-sharp order, gave human-like blur robustness. https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2023.1047694/pdf
- vogelsang et al., impact of early visual experience on later usage of color cues (science 2024). https://doi.org/10.1126/science.adk9587
- achille, rovere, soatto, critical learning periods in deep networks (iclr 2019). https://arxiv.org/abs/1711.08856
- geirhos et al., imagenet-trained cnns are biased towards texture (iclr 2019), source of the cue-conflict test. https://arxiv.org/abs/1811.12231, stimuli https://github.com/rgeirhos/texture-vs-shape (cc by 4.0)

### what the two closest papers report

read from the arxiv full texts (cai v2 html, lu arxiv pdf) on 2026-12-05.

| | dose-matched shuffled control | persistence after clean training |
|---|---|---|
| cai et al. | yes, roughly. for SHF "data from all 5 stages are merged into a single pool, with each mini-batch randomly sampled from this pool", and for CombDiet-SHF "the same data distribution, architecture, and training duration". | partly. CombDiet runs the diet for the first 30% of epochs, then standard ssl for the rest, and CombDiet beats CombDiet-SHF at the end. that is one endpoint after a clean phase, not a curve over clean epochs, and it is self-supervised. |
| lu et al. | yes. "sensitivity values for acuity, contrast, and colour were randomly shuffled in time" (fig. s8, 3 seeds); chronological keeps higher shape bias after about 20 simulated months. | not as a separate test. the shuffled comparison is plotted from newborn to 25 years (fig. s8). fig. s2 says the chronological model's shape bias "emerges very early by 20 months and gets maintained" (no shuffled comparison there). i found no clean-only continuation after the diet. |

so the dose-matched shuffle is done in both. what is left is an explicit persistence curve (diet, then n clean epochs, chronological vs shuffled vs late-only) in the supervised setting. that is what this repo runs, small.

## the remaining gap

developmental minus dose-matched shuffled, paired by seed, measured right after the diet and again over a clean continuation phase, plus a late-only control (a quarter of the dose given at the end). at this scale it can only say whether the effect shows up at all on cifar; it cannot speak for imagenet-scale models.

## setup

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python scripts/get_data.py --root data
```

get_data downloads cifar-10 through torchvision (about 170 mb, md5 checked) and 350 geirhos stimuli (about 23 mb) for the 7 classes that map to cifar-10: airplane, car->automobile, bird, cat, dog, boat->ship, truck. the other 9 geirhos classes have no cifar-10 counterpart. the file list is in scripts/geirhos_manifest.txt. data/ is gitignored.

## how to run

```
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_pilot.py --e1 6 --e2 6 --seeds 0 1 --out results/pilot
.venv/bin/python scripts/summarize.py results/pilot > results/pilot_summary.md
```

run_pilot uses mps when available. on the shared mac it must run under the heavy-job lock (see docs/results.md). finished runs are skipped, so it can be resumed.

## layout

- src/devorder/degrade.py: batched per-image blur, saturation and contrast from one level p.
- src/devorder/schedules.py: the five phase-1 schedules.
- src/devorder/train.py: two-phase training and evaluation.
- src/devorder/data.py, metrics.py: cifar-10, geirhos probes, shape bias restricted to the 7 mapped classes.
- docs/plan.md: hypotheses, kill criterion, scope.
- docs/results.md: what ran and what did not.
- docs/note.md: the replication note (question, prior work, setup, results, limits, verdict).

## open problems

anyone is welcome to pick these up; the code runs on a laptop or one small gpu.

- the noise result (+0.054 under gaussian noise, 8 of 8 seeds) is at 32 px with a 1.1m-parameter resnet. does it hold at imagenet scale, where cai et al. and lu et al. ran?
- why does the developmental ramp cost 0.100 under low contrast in every seed? one untested reading is that the ramp stops showing low-contrast images early while the shuffled diet keeps showing them.
- late_only gets its dose only at low learning rates, so it is not a clean dose control. a dose control at matched learning rate would separate order from dose properly.
- self-supervised training (cai et al.'s main setting) was not run.

## status

pilot done for all 5 schedules x 2 seeds. the kill criterion triggered: developmental minus dose-matched shuffled shape bias is within seed and probe noise, and developmental is worse, not better, under blur and low contrast right after the diet. the late_only control does not change that: right after the diet a quarter of the dose given late gives about the same numbers as the full ramp, and after 6 clean epochs late_only is back to clean. pilot numbers only; details in docs/results.md, write-up in docs/note.md. no further runs are planned.
