# Stage 418, attempt E: one straight-line layer trained with the contrastive loss. Written before any of it was run.

Asked for by the project's coordinator (relay of 28 Dec 2026, 21:31 GMT). A processor job; no graphics card. Known when this was written: A .345 / .854 (T1 / FLAIR), C .413 / .839, D1 .554 / .853, D2 .599 / .843, the fine level alone .72 / .91 with 128 predicting numbers. The fresh draw (RULES_E.md, part 2) was running and nothing of it had been read. The recipe comes from the coordinator's made-up pictures and is used as it was given.

## Network and training
- Input, each scan type: all pattern scores of the 1,121 training people's patterns, natural sizes, divided by one number so that the mean squared length over the training people is 1. E1: the three levels side by side (RULES_E.md). E2: the equal-spread scan without levels (attempt A's).
- One layer per scan type, no bias, 512 numbers. Start: normal times .01, separate for T1 and FLAIR. The weights live on the pattern scores, so a start is a random mixture of patterns of the training people's scans, not random weights on voxels (which would let through noise that no training scan has and read less before training; asked for by the coordinator, 21:43 GMT, before the job was sent).
- Each step: 32 training people, without repeats. Crowd: to each scan is added scan j minus scan k, j and k drawn at random from the training people, apart for T1 and FLAIR. The code: batch mean subtracted, divided by the batch SD + .0001, scaled to length 1. InfoNCE in both directions; learned temperature (starts at a factor of 10, learning rate .01, at most 100).
- SGD, momentum .9, learning rate 1.0, 3,000 steps. The last step counts. Starts 1, 2, 3.
- A new person's code is the layer's plain output. Spots, people and reader as in attempts A to D.

## Question
R2 of the spots in the 431 new people, the mean of the three starts, from T1 and from FLAIR. HOLDS: both .40 or more. IN PART: FLAIR only. NO: otherwise. E1 and E2 each get a word; all starts are shown.
Second question: does training add anything? The trained layer minus its own start (mean of the three pairs), T1: YES if the interval over people lies above 0. A one-layer network reads the same patterns as attempt D1, so holding alone does not show that the loss helped.

Described: without the crowd; the starts; the loss at the end (mean of the last 100 steps); the right partner among 32 and among all 431 new people; how many directions the code uses (participation ratio over the training people).

## Fresh draws
The same scans as RULES_E.md part 2 (seed 4181 decides; 4182 and 4183 described), learned again there. E1 and E2 are CONFIRMED if the mean of the three starts reads .40 or more from both scans. If the reader with labels is below .50, the draw can't tell.
Also there, described only, because it was picked after its first reading: the fine level alone, 512 and 128 numbers that predict the other scan.

## Checks
The three-level patterns are made again and D1 must come out within .001 of its first reading; shuffled amounts below .05 for the trained codes; the loss is finite.
What cannot be concluded: the scans are bank_n4_96's, where T1 and FLAIR were put into the template apart (median 1.4 mm between them); the drawn spots lie at the same voxels in both and don't suffer from that, real structures may.
