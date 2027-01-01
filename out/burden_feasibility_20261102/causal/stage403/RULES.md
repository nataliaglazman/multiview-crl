# Stage 403: wider region codes (64 numbers in place of 32), contrastive and autoencoder

Natalia, 28 Dec 2026, 15:37 GMT: "can we do all 3", on a list of three tests with costs (thread "Find contrastive's advantage in the codebase"). This is the first: "Region codes at 64 numbers, both models ... about 13 GPU hours a copy per model."
Covered: 32 training runs (8 V100 jobs, at most 30 GPU hours), their exports, one CPU scoring job. Not covered: more copies, other widths, commits, pushes. A job that fails is not sent again without a new yes.

<!-- RULES START -->
## Rules (28 Dec 2026, written before this stage's code, runs or scores)

### Why

Seen in the saved training curves (stage 330, seed 42, group numbers): the 16 region networks do not finish their task (new people matched 90 to 99.6%, held-out loss .06 to .50) and use 23 to 26 of their 32 code directions. The whole-brain
network finishes its task by step 2,000 and uses 46 of 512. So the region code may be too narrow. Never trained: a region code wider than 32.

### Runs

- **C64, contrastive:** stage 330's arm F16, seed 42 (16 regions, each alone in a window of 96 voxels of the 1 mm scans, look-alike batches of 31 neighbours read again every 500 steps, shifts up to 3 voxels, turns up to 3 degrees, batch 32,
  20,000 steps, stage 301's trainer, 1,121 training people) with `--content-units 64` in place of 32. Nothing else changes.
- **A64, autoencoder:** stage 352's region autoencoder (C64's command plus `--recon-only`, decoder built for the window), also with 64.
- One copy each. 32 runs.

### Codes

- C64: each region at its own stopping point (lowest held-out matching loss among the checkpoints every 2,000 steps, the earlier on a tie: stage 267's rule, as stage 330).
- A64: each region at its contrastive partner's stopping point (stage 352's main reading step).
- The 16 regions side by side: 1,024 numbers a scan.
- Saved, not trained again: **C32** (stage 330's F16, seed 42, `stage330/joined/F16_s42.npz`), **A32** (stage 352's, `stage352/joined/Ap_s42.npz`), and a second copy of C32 (seed 1).

### Reading

Stage 384's reader, unchanged (`read384.py`): 253 FreeSurfer measures, 982 people in five folds, scored on the 272 people no network trained on, 1,000 resamples of them. Every column is scaled alike and the kernel's width is divided by
the number of columns, so a wider code gets no head start from its size. **Main number: R² with both scans side by side, mean over the 253 with the families counted alike.**

### Questions and words

Each is a difference of main numbers with its 95% interval over the resampled people. **Line .010** (stage 392's): "yes" needs the difference at .010 or more and the interval above 0; "no change worth having" needs the whole interval
under .010; anything else is "can't tell".

1. **THE EDGE: does contrastive's lead over the autoencoder grow?** (C64 − A64) − (C32 − A32).
2. Does the wider code help contrastive? C64 − C32.
3. Does it help the autoencoder? A64 − A32.

Also given, no word: the lead itself, C64 − A64, with its interval.

### Described only (no words)

- The same with one scan (mean of T1 alone and FLAIR alone); the plain mean over 253; the 84 measures; each family.
- C64 against two 32-number copies side by side (C32 seeds 42 and 1): the same number of columns, so it shows whether one wider network beats two narrow ones.
- Bias left (stage 384's `bias_part`: the gentler and the usual adjustment) for C64, A64, C32, A32, both scans and one.
- From the curves: matching of new people, held-out loss and directions in use at each region's stop, 64 against 32.

### Gates: if one fails, nothing is compared

- **G1.** All 32 runs end with DONE and hold 11 evaluations. C64's settings are stage 330's F16 but for the width. Each A64 run has its C64 partner's settings but for the loss and starts as the same network (held-out matching loss at
  step 0 within .002): stage 352's check.
- **G2.** This stage's reading of C32, A32 and C32 + its second copy equals stage 384's saved ones within 1e-4 for every measure (T1, FLAIR, both).
- **G3.** No output that leaves the cluster holds a subject ID.
- Training check, reported with the result and not a gate: A64's held-out rebuilding error at step 20,000 against step 0 and how many regions were still improving; C64's training loss at step 50 and at the end.

### Limits, named beforehand

- **One copy.** The intervals cover the choice of people, not training luck. Two copies of C32 differ by about .006 in the main number (stage 384), so a difference near .010 may be luck.
- C64 and A64 start from other random weights than C32 and A32 (the last layer has another size).
- Look-alike batches differ between contrastive and autoencoder runs, as in stage 352.
- The autoencoder is read at its partner's step only.
- The same 272 people have judged many stages.
- Rehearsals on made-up scans are for errors and speed only.

### Expectation (before any run; low confidence)

Question 2 "yes": 40%. Question 3 "yes": 35%. Question 1 "yes": 15%; "can't tell": 55%.
<!-- RULES END -->
