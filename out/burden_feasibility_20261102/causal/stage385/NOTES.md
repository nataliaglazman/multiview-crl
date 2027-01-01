# Stage 385: does the autoencoder still miss lesion burden when it is trained with the contrastive model's shifts?

Rules written 28 Dec 2026 06:11 GMT, before any code, training or score of this stage. A Claude session on the lab PC, for the project thread
"Can you double check that the simulated comparison was fair?". Simulated scans only.

**The user's words.** 28 Dec 2026, 06:10 GMT: "Yes", to "five autoencoder runs with the same shifts, with both models scored on newly
simulated people. It needs one GPU job of roughly 3 to 4 hours, judging by the earlier runs." (quoted by the project's assistant, which also
wrote the brief these rules follow). Nothing else is approved: no other run, no commit, no push, no deleting.

## Why

Contrastive codes of 10 units read lesion burden (stage 97) and autoencoder codes do not (stage 123). But only the contrastive model was
trained with random shifts and turns, and its one run without them (stage 50) lost burden too. Also, its settings were chosen on the
same 1,000 test people that both models are scored on.

## Arm AE-shift

- Stage 123's `ae_bank.py`: 10 units, seeds 66 to 70, 20,000 steps, batches of 32, learning rate 1e-4, same encoder, starts, decoders and loss.
- **One change:** the encoder's input is moved by `warm.jitter(x, 2, 3, rng)`, the function and sizes of stage 97's recipe: up to 2 voxels and up to
  3 degrees about each axis, a new draw for every person and scan type, the residual channel moved with its scan. `rng` is seeded with the run's seed + 1, as there.
- **The decoder rebuilds the unmoved scan.** Validation uses unmoved scans, as stage 123's.
- Run:ai may move a job, so the loop can also continue from a save (as stage 306's). With shifts of 0 it must repeat `ae_bank.py` exactly (checked before training).

## New people

- 1,000 people from the main bank's generator and settings, person seed 385042 (used by no stage). Only the draws of the people change: the graph's weights,
  the renderer and its reference intensities stay the main bank's.
- Everything learned from data comes from the main bank's 2,000 training people: intensity scale, mask, average scan, 16 components, residual scale, tail statistics.
- **Check first (G0):** 20 of the existing test people drawn again with their own seed must repeat the saved scans, residuals and factors. Any difference is reported.
- **G1:** no new person shares factors with a main-bank person; each factor's mean is within 4 standard errors of the training people's and its SD within 10%.
- **G2:** the code that writes the new people's codes repeats the saved codes on the old test people.

## Reading

- On the new people: contrastive (stage 97, seeds 66 to 75), old autoencoder (stage 123, seeds 66 to 75), AE-shift (66 to 70).
- **Main measure:** lesion burden's own part, R², T1 alone and FLAIR alone, stage 184's readers (linear and kernel), five folds within the new people.
  **The kernel one decides. Kept** = at least .40 in both scans.
- **Main difference:** contrastive minus AE-shift, paired on seeds 66 to 70. Interval: 95%, resampling seed pairs and people together, 10,000 draws, on the held-out
  predictions (the readers are not fitted again).

| Result | Word |
|---|---|
| AE-shift keeps burden in 4 or 5 of 5 runs | **the missing shifts explained the miss** |
| kept in 0 or 1, the difference is at least .20 in both scans, and both intervals are above 0 | **the gap holds with shifts** |
| anything else | **not settled** |

**This never shows that the loss alone is the reason.** Similar batches and the prediction loss still differ between the models.

## Gates

- The contrastive runs keep burden on the new people in at least 8 of 10.
- AE-shift: every loss is finite, and the validation error at step 20,000 is below that at step 2,000 in both scans, in every run.
- If a gate fails, no word is given.

Reported beside the word: the rebuilding error (unmoved input) against the old autoencoder's and 10 principal components' (fitted on the training people),
and its change over the last 4,000 steps. If the mean error still falls by over 5% in either scan, that is said next to the word.

## Described, no rule

- The other six factors' own parts, and the linear reader.
- The bias left in the simulated causal test (stage 306's rule 2: the paper's estimator with its usual penalties, 200 studies, task seeds 100 to 299, true effect 1), with T1,
  FLAIR and both scans, for the three arms on the new people.

## Running it

One Run:ai A100 job of five runs, as stage 123 (the PC's GPU is in use). No score is read before all five are done. Results: `RESULT.txt`.

## Log

- 28 Dec 06:11 GMT rules written (hash in rules_sha256.txt; the text above this Log is `RULES_as_written.md`).
- G0: 20 old test people drawn again: factors, volumes, cells and both scans equal exactly; residual channels differ by rounding only (max .0039, mean 7e-07). G1 passes (gate_g1.txt).
- test385.py: all pass (no moves = ae_bank.py exactly; targets unmoved; stopped and continued = unbroken).
- 06:16 GMT job burden-s385 submitted, started 06:16:57 on an A100.
- G2, 06:52 GMT: all 20 older runs give their saved codes exactly on the old test people (largest difference 0; logs/scorer_test_encode.log).
- 07:01 GMT, before any new score: score385.py (51de0f265ca6) tried on the old people, repeats the earlier reads and rebuilding errors (logs/scorer_test_score.log). Seen there: the OLD autoencoder's validation error was itself still falling 10.8% / 16.1% (T1 / FLAIR) over its last 4,000 steps (seeds 66-70).
- 07:02 GMT watch385.sh started; it copies, encodes and scores once, after DONE. (The scorer needs MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 on the PC: 20 s a code file instead of minutes.)
- 10:15 GMT all five runs done and copied, checksums equal; 10:28 scored once (`RESULT.txt`, `result.json`).

## Result (28 Dec 10:28 GMT): **THE GAP HOLDS WITH SHIFTS**

- Both gates pass. AE-shift keeps burden in 0 of 5 runs (kernel R2 -.02 / .01, T1 / FLAIR), contrastive in 10 of 10 (.68 / .68) on 1,000 people nobody had seen. Paired difference +.697 [.652, .739] and +.673 [.620, .721].
- Recounted with separate code and other folds (`recount385.py`): contrastive .678 / .679, old autoencoder -.006 / -.001, AE-shift -.005 / .001.
- Bias, five paired seeds, T1 / FLAIR / both: contrastive .084 / .082 / .069; old autoencoder .184 / .184 / .137; AE-shift .174 / .166 / .122. Shifts take a little of the lead (both scans .068 -> .053); no interval was ruled for this, so described only.
- Shifts help the autoencoder's other reads a little (FLAIR sulcal .50 -> .62, ventricle .18 -> .25, temporal .57 -> .65).
- The old reads were not flattered by choosing settings on the old test people: contrastive .66 there, .68 here.
- **Limits.** (1) AE-shift rebuilds unmoved scans worse (84.5 / 76.0) than without shifts (51.1 / 56.7) and than 10 principal components (63.6 / 62.2), its training loss still fell about 10% in the last 4,000 steps, and so it is not fully trained: longer training is untested here. Stage 306's 64 units for 60,000 steps without shifts still missed burden, but failed its own rebuilding gate too. (2) Look-alike batches and the prediction loss still differ, so this does not say the loss alone is the reason. (3) One simulator, one lesion strength, 10 units.
