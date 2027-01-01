# Stage 438: is contrastive's lead over the autoencoder, tuned against tuned, still there on new people? Rules, written before any code or run.

Natalia, 29 Dec 2026, 15:49 GMT, chose "Confirm on a new split of people" on the card "Confirm contrastive's lead on a new split of people next?" ("Both tuned models trained again with other people left out, rules first, at most 18 GPU hours.").

## What was known before
- Paper's split, whole brain, 2 mm, 253 measures, 272 people, three copies each (stages 404 and 424). T = tuned contrastive (stage 404's set-up D: batch 64, 63 look-alike neighbours, 20,000 steps). AE = tuned autoencoder (stage 353's set-up C: random batches, learning rate 3e-4, batch 32, 40,000 steps). S = contrastive before tuning (batch 32).
- Reading, both scans: T .283, S .265, AE .235; T - AE +.048 [.025, .067]; one scan +.062 [.040, .078].
- Bias left, T less than AE: both scans .018 [.006, .032] gentler, .020 [.011, .028] usual; one scan .032, .029.
- Own part of the faintest third, both scans (stage 424's add-on, described): T .091, S .072, AE .051; T - AE +.041 [.024, .050].
- Bigger batches (128, 256) helped neither model in the tuning (stage 424), and the autoencoder at batch 64 was level with batch 32.
- This lead was first looked at after the fact, on 272 people who have judged many tests. This stage asks whether it is there on other people, with nothing chosen again.
- My guess before any run: confirmed 45%, confirmed in part 35%, not confirmed 20%; pooled T - AE in reading about +.035.

## What is trained
The two splits of stage 418 (a and b; adni/stage418n2/a and /b; drawn with seed 418 before these rules, each with 1,121 training people and another 272 measured test people; a and b share no test person, and none with the paper's 272).
- **T**: set-up D exactly as in stage 404's final runs, seeds 42 and 1, on each split: 4 runs.
- **AE**: set-up C exactly as in stage 353's final runs, seeds 42 and 1, on each split: 4 runs.
Nothing is tuned or chosen on these splits. No other set-up, seed or split is run.
Already there, one copy per split, and read beside (described only): S (seed 42 on a, seed 1 on b) and the fine-detail contrastive network of stage 418.

## Reading
Stage 384's reader as stage 424 used it, with each split's own people table (stage 418's): 253 measures, the split's 272 test people, both scans (one scan beside). Bias left by the gentler and by the usual adjustment, as stage 424's reading job computed it.
- Per split and model: the mean over its two copies. Intervals: 1,000 times, people drawn again within each split and the copies drawn again.
- Pooled: the mean of the two splits' values; differences are taken within a split first, then pooled.

**The question: T against AE, pooled, both scans.**
- **"LEAD CONFIRMED"** if T reads at least .03 more, its 95% interval is above 0, the difference has the same sign in both splits, AND T leaves less bias by both adjustments with both pooled intervals above 0.
- **"NOT CONFIRMED"** if the reading interval includes 0 or lies below it, or neither bias interval is above 0.
- Otherwise **"CONFIRMED IN PART"**, with what holds.
Beside, described only, no words: one scan; each split by itself; by family of measures; hippocampus, ventricles, lesion load; the own part of the faintest third and of all 253 (stage 418's list and own parts; the own sizes of the ten structures are NOT used, they were fitted with the paper's test people); T against S with the same seed and split; new people matched, loss on new people and directions in use.

## Gates
- **G1.** The trainer is stage 404's warm.py, unchanged (checksum).
- **G2.** Each run ends with DONE and holds all its evaluations; its settings equal those of the paper-split final run of the same set-up and seed (T: stage 404's; AE: stage 353's) except the scan folder and the output folder. Training loss at least halves from step 50 to the end.
- **G3.** No test person of a split is among the training people of a run on that split (counts only).
- **G4.** No output that leaves the cluster holds a subject ID.
- **G5.** Before any new number is believed, the reading job gives stage 418's saved readings for S on each split again (within .0005).

## Limits, named beforehand
- Two copies of each model per split, not three: the mean of two stands where earlier stages took the middle of three.
- The set-ups of both models were chosen with people of these test groups taking part: 135 of the 544 were among the 180 judges of the tuning, the others trained the tuning runs. The same for both models. No new network sees a test person in training.
- Both test groups have been read before with other codes (stage 418), so they are new to T and AE but not untouched.
- Whole brain at 2 mm only. With small matches or the fine-detail task in both models the lead is smaller (stages 418, 420); this stage does not test those.
- A job that fails or reaches its hour limit is not sent again without a new yes. If a model then has one copy on a split, that split is read with one copy and the report says so; if it has none, that split is not read and the answer is at most "confirmed in part".
- At most 8 training runs and 18 GPU hours: each T run may take at most 1.5 hours and each AE run at most 3.0 hours (measured: 1.3 and 2.7).
