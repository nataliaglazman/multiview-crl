# Stage 405: a finer last layer (12³ × 8 in place of 6³ × 64), 1 mm, whole brain, both models

Natalia, 28 Dec 2026, 15:04 GMT, proposed: "Keep the 1 mm input for both models and change the contrastive encoder's final convolution": spatial grid 6³ to 12³, feature channels 64 to 8, the same 13,824 features before the code, 512
outputs. 15:37 GMT: "can we do all 3" (thread "Find contrastive's advantage in the codebase"); this is the third: "about 6 GPU hours a contrastive run at 1 mm, 11 for the autoencoder." Covered: one contrastive and one autoencoder run
(V100, at most 24 GPU hours), their exports, one CPU scoring job. Not covered: more copies, the region networks, commits, pushes. A job that fails is not sent again without a new yes.

<!-- RULES START -->
## Rules (28 Dec 2026, written before this stage's code, runs or scores)

### Runs

- The 1 mm whole-brain network today (stages 276 and 290, "R1"): five convolutions, each halving the grid (16, 32, 64, 64, 64 channels, kernel 4, stride 2, GELU), to 6³ × 64, then one linear map 13,824 to 512.
- **Here the fifth convolution is replaced** by one that keeps the 12³ grid and gives 8 channels (64 to 8 channels, kernel 3, stride 1, padding 1, GELU): 12³ × 8 = 13,824 features, then the same linear map to 512. The first four
  convolutions, the scans, shifts (3 voxels), turns (3 degrees), look-alike batches, batch 32, 20,000 steps and trainer are R1's.
- **F, contrastive,** seed 42. **G, autoencoder,** seed 42: F's command plus `--recon-only`, with the decoder of stage 313's 1 mm autoencoder (P1) unchanged.
- The trainer is a copy of the one R1 and P1 were trained with, with one option, off by default; with it off the copy must train exactly as the original (same weights to the last bit on made-up scans, processor, deterministic).

### Codes

- F at its stopping point (lowest held-out matching loss among the checkpoints every 2,000 steps, the earlier on a tie) and at step 20,000. G at F's stopping point ("trained as long") and at step 20,000.
- Saved, seed 42, not trained again: **R1** at its stop (16,000) and at step 20,000; **P1** at R1's stop (P1t) and at step 20,000.

### Reading

Stage 384's reader, unchanged, 253 FreeSurfer measures, the 272 people no network trained on. Main number: R² with both scans side by side, mean over the 253 with the families counted alike. **Main reading step: the contrastive
model's stop, the autoencoder trained as long.**

### Questions and words

Differences of main numbers with 95% intervals over the resampled people. **Line .02:** "yes" at .02 or more with the interval above 0; "no change worth having" if the whole interval is under .02; else "can't tell".

1. **Does the finer layer help contrastive?** F − R1.
2. **THE EDGE: does contrastive's lead over the autoencoder grow?** (F − G) − (R1 − P1t).
3. Does it help the autoencoder? G − P1t.

If a word differs between the main step and step 20,000, the reading is "the steps disagree: no claim", with both shown.

### Described only

One scan; the plain mean, the 84, each family; the hippocampus and its neighbours (the medial temporal measures); bias left (stage 384's `bias_part`); matching of new people, held-out loss and directions in use from F's curve
beside R1's.

### Gates: if one fails, nothing is compared

- **G1.** The copy check passes before any job is sent.
- **G2.** Both runs end with DONE and hold 11 evaluations; F's settings are R1's (seed 42) but for the new option, G's are F's but for the loss; G starts as F does (held-out matching loss at step 0 within .002). The log says that the
  last map is 12 x 12 x 12 x 8.
- **G3.** This stage's reading of R1 and P1t equals a saved one where one exists; where none exists for this reader, the reader is first checked on stage 384's C32 (within 1e-4).
- **G4.** No output that leaves the cluster holds a subject ID.

### Limits, named beforehand

- **One copy each.** Three copies of R1 differ in reading by up to about .01, so a gain near .02 may be luck; a clear result here would need two more copies (not approved).
- The new layer starts from other random weights than R1's fifth layer.
- Earlier evidence points to a small effect: stage 273 (finer extractor averaged to 6³: +.012 and +.020, under .03), stage 274 (coarser 3³: level), stage 367 (the trained 12³ × 64 map read no more than the 6³ map).
- Stage 400 (28 Dec, the 16 region networks, no training): their finer layers averaged in small boxes read .02 to .03 more than their last layer. That is another way of reading saved networks; here a network is trained with a finer last layer and its code is read. Not the same test.
- The same 272 people have judged many stages.

### Expectation (before any run; low confidence)

Question 1 "yes": 12%; "can't tell": 50%. Question 2 "yes": 8%.
<!-- RULES END -->
