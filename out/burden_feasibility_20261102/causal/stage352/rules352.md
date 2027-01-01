<!-- RULES START -->
## Rules (26 Dec 2026, written before this stage's code, scans, runs or scores)

### Question

Networks trained on one region each do better than one network trained on the whole brain. All of those networks were contrastive. Is the gain from regions, or from contrastive learning on regions?
Here an autoencoder is trained on the same regions: each code must rebuild its own scan. Everything but the loss, and the decoder it needs, stays as in the contrastive runs.

### Part 1. Simulated scans: does a region autoencoder keep the faint spot?

- **Runs.** Stage 302's arm Rr (the 17-voxel cube, 8 numbers a scan, random batches, shifts of up to 2 voxels, turns of up to 3 degrees, 20,000 steps) plus `--recon-only`. Seeds 6 to 15, ten runs, on the lab PC.
  Trainer: stage 301's copy, which can go on after a stop (`--resume-every 1000`) and otherwise trains as Rr's did (stage 301, gates C and S).
- **Scans.** The cube scans were deleted on 23 Dec. They are written again by stage 302's own script, and all six files must have the checksums saved in the old folder. If one differs, nothing is trained.
- **Reading.** Stage 302's, unchanged: the kernel readout of each factor's own part on 1,000 test people. A code holds the spot if its own part reads at .40 or more in both views. Each code is read at step 20,000, as Rr's were.

| codes holding the spot | word |
|---|---|
| 5 or more of 10 | **a region code keeps the spot with an autoencoder too** |
| 2 or fewer | **it does not** (only if the training check passes) |
| 3 or 4 | **unclear** |

- Contrastive learning kept it in 7 of 10 (Rr). Ten runs show only large differences: **from the counts alone nothing is ever called "as much as" or "less than" contrastive.** Beside the count: every seed's reading, and the paired
  difference (autoencoder minus Rr, same seed, same starting network), its mean with a 95% t interval over the ten seeds.
- **Training check, fixed now.** The error is the mean squared error over the cube's 4,913 voxels only, on the 400 validation people, unmoved scans, averaged over the two views. "Gain" is how far it lies below the error of guessing
  the average training scan. The yardstick is the gain of 8 principal components a view, fitted on the training people's cube scans (what the best linear 8 numbers rebuild). A run passes if
  (a) at step 20,000 its gain is at least .90 of the yardstick's, and (b) the error is no longer falling: from step 14,000 to 20,000 it drops by less than 5%. The check passes if 8 or more of 10 runs pass both.
- **If the check fails and the spot is held in 2 or fewer: "undertrained, no claim",** not "regions do not help". A failed check does not change the other two words; it is reported with them.
- **Bias.** Stage 302's treatment-effect task, unchanged (100 tasks, true effect 1, the spot a common cause): the whole-brain contrastive code W alone, and with the region autoencoder's code beside it. Its words for the join: repaired, not repaired,
  unresolved, void. Also the paired difference of bias between W + region autoencoder and W + Rr. Known: W .0925 / .0936; W + Rr .0490 / .0500; W + the true spot .0258 / .0281.
- **No whole-brain partner.** No autoencoder was ever trained on these scans, on the cube or on the whole brain. The saved whole-brain autoencoders (stages 123 and 306, `runs/ssl_ae_recon_restail_*`) saw the main bank, which has no such spot, with another
  network and trainer. **So this part can only show whether a region autoencoder keeps the spot. It cannot show that the region is what helped.**

### Part 2. ADNI, 1 mm: do regions help an autoencoder, and does the loss still matter on regions?

- **Runs.** Stage 330's arm F16, seed 42 (16 regions, each alone in a window of 96 voxels, 32 numbers a scan, look-alike batches, 3 mm shifts, 20,000 steps, batch 32, 1,121 training people) plus `--recon-only`, with the decoder built for the window (96),
  not for the bank's 192. One copy, 16 runs, Run:ai V100s, at most 30 GPU hours. Before training, the start-up check of the job compares settings and start with F16's own run.
- **Four codes, one copy each, all seed 42, 512 numbers a scan:** region autoencoder; region contrastive (F16, stage 330); whole-brain autoencoder (stage 313); whole-brain contrastive (R1, stage 290).
- **Reading step.** Main: the contrastive partner's step (each region: F16's own stop for that region; whole brain: R1's 16,000), as stage 339's P1t. Also: the autoencoder's own best step (lowest held-out rebuilding error), and step 20,000. Both autoencoders
  are always read at the same kind of step; the two contrastive codes stay at their own stops.
- **Measures.** Stage 339's: how well the 84 brain measures are read (R², 272 people no network trained on), the bias left (gentler adjustment), each with one scan and with both; and the causal graph score (seven measures, 400 studies, both scans).
- **Contrasts,** signs set so that above 0 means "better":
  - **(a)** region autoencoder against whole-brain autoencoder: do regions help an autoencoder?
  - **(b)** region contrastive against region autoencoder: does the loss still matter on regions?
  - **(c)** the gain from regions under contrastive learning minus the gain under the autoencoder.
- **Words, for each contrast and measure.** **Counts:** at least .02, its 95% interval on one side of 0. **No difference:** the whole interval within .02 of 0. **Unclear:** anything else. For the graph score the line is .05, as in stages 331 and 339, because it
  moves more; one copy has no pairs of runs to compare.
- **Steps.** If the word (with its sign) is not the same at all three steps, the reading is **"the steps disagree: no claim"**, with the three words shown.
- **Main reading: the bias left, one scan and both.** Reading and graph stand beside it with their own words.
- **Training check.** For each region: the held-out rebuilding error at step 20,000 against step 0, and the step of its lowest value; how many regions were still improving at step 20,000 (lowest at the last evaluation). If more than half were, the autoencoder's
  numbers are called a lower bound.

### Gates of part 2: if one fails, nothing is read

- All 16 runs have 11 evaluations, F16's settings but for the loss, and F16's starting network (held-out matching loss at step 0 within .002).
- The scoring job makes some saved numbers of stages 328, 331 and 339 again within 1e-6; "nothing adjusted" is the same in every part.
- The region autoencoder's code with its people shuffled leaves the bias as it is with nothing adjusted (within .02) and scores at most .10 in the graph.

### Limits, named beforehand

- **One copy.** The intervals cover the choice of people, not training luck. In stage 339 three copies of one arm lay up to .013 apart in bias, so a gap near .02 may be luck.
- Look-alike batches differ between the arms, because each network picks its own from its code. That is part of the loss's effect here, not controlled. In part 1 batches are random and the same.
- The rebuilding loss also counts the empty space around a region with weight .1 (about 83% of all weight in the cube, a third in the 1 mm windows). Empty space is easy to rebuild, so this is mostly a scale, but the total loss looks better than the
  region's own error; hence the check inside the cube.
- A region autoencoder has its own decoder for each region: 16 decoders against one.
- The same 272 people have judged many stages.
- Trials are for speed and errors only. No outcome measure is read from them.

### Expectation (before any run; low confidence)

Part 1: the spot is held in 2 or fewer (55%), because it adds little to the squared error. Part 2: (a) counts, regions help the autoencoder (75%); (b) counts, contrastive still leaves less bias on regions (65%); (c) unclear (60%).
<!-- RULES END -->
