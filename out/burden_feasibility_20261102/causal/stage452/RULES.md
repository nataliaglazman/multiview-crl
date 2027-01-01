# Stage 452: parcels that show the same thing, and three ways to correct for it

Rules written 29 Dec 2026, before any number of this stage was seen from real people. Freeze: `frozen_at.txt`.
**Asked:** Natalia, 29 Dec 2026, 19:51 GMT: "beacuase the parcels are likely to show similar things, is there a way to correct for this?" One processor job on saved codes: answered on a card, 20:00 GMT, "Yes, run it". The project's assistant wrote the brief (19:56). No training, no graphics card, no commit, nothing deleted.

## Known before

- **Stage 446**, contrastive, mean of T1 and FLAIR, markers that hold .16 of a brain measure: PC links the right parcel in 1% (177 people) and 5 to 6% (613); the group rule finds a link in 23% and 62%, but names 14 and 11 of the 16 parcels. False alarms of the group rule 1 to 3%.
- **The assistant's made-up brains:** with a shared node and own parts PC at 5% gives more false links (21 to 33% of graphs against 10 to 17%), so a stricter level is needed. At equal false alarms and 613 people a whole-brain cause is found in 100% (today 48%, all at a wrong parcel); part whole, part local: right place 52% against 67%. With 177 people little gain but for whole-brain causes (38%).

## Codes and people

Stage 446's: region contrastive (three copies), region autoencoder (one), 16 parcels, 1 mm; the same people (177 drawn from the 219 unseen people with FreeSurfer; 613 drawn from 792 with training people, "trained on" adjusted for). Age, its square and sex as in stage 446. One scan (T1, FLAIR, mean of the two answers) and the average of both scans' paired patterns.

## Ways

- **Today:** stage 446's 16 parcels, its cut (3 patterns, those that agree between scans), its level 5%, beside at most 2 other nodes. Its program, unchanged.
- **Way 1, shared node (main):** W = the 2, 5 or 10 main patterns of all parcels' numbers together, one set a scan, paired between the scans; training people only. Each number less what W predicts (weights from training people); each parcel's own part cut to 3 paired patterns. PC with W and 16 own parts. Described beside it: own parts of left-right pairs (parcels that each cover the other's mirror image most) and the single ones.
- **Way 2, from large to small** (Meinshausen 2008): is the whole brain linked; then the halves of each area that passed, down to one parcel. Areas: average linkage of the parcels by likeness in training people. Each test asks what an area adds beyond all parcels outside it; p x 16 / its number of parcels, never smaller than that of the area around it. The smallest areas that pass are named.
- **Group rule:** stage 361's, as in stage 446.
**Settings** (number of shared patterns; level 5, 2 or 1%; for way 1, way 2 and the group rule): chosen in the job for 177 and for 613 people on another draw of made-up markers (contrastive and autoencoder alike): among settings with no more false links than today's, the fewest markers without a link; within .01 fewer patterns, then the stricter level; if no setting has as few, the strictest level.

## Known answers

40 rounds. **Place:** 24 of stage 361's measures and lobes with a known place. **Whole brain:** total grey matter, grey and white matter, both lateral ventricles, mean thickness of all areas; the right answer is W (or an area of more than 4 parcels). A cause holds .16 (main) or .30 of a marker; two draws of noise. **No cause:** 40 markers.
Answers: no link; right place (a parcel, pair or area of at most 4 parcels that holds a right one); wrong place (such a group of wrong parcels only; for whole-brain causes every place counts as wrong); whole brain or a large area. A marker can have more than one.

**Words**, for contrastive (mean of three copies), .16, against today, at 177 people; beside it at 613. The two kinds of cause count alike.
- **CORRECTS FOR IT:** markers without a link fall by at least 10 points with a 95% interval below 0, wrong places of place-markers rise by at most 1 point, false links are at most 1 point above today's.
- **FINDS THE PLACE BETTER:** the right place is found at least 10 points more often for place-markers, interval above 0, the same two conditions.
- Else NOT SHOWN; with more false links: NOT COMPARED. Way 1 is the main one, the others are second readings.
Intervals: people (scaled for drawing from the pool, from what two draws of noise share), copies, and measures.

## Described only

- How much of a code W holds, and how well its patterns agree between T1 and FLAIR; stage 446's one-scan part of the links between parcels as they are, with W of both scans adjusted for, and between own parts: contrastive and autoencoder.
- **Real graphs** with way 1: W, 16 own parts, age, sex, APOE4, markers, cognition; 177 unseen, 613, with PET, with site and settings. Shares: 100 repeats with 80% of the people. No arrows. A missing link is never "no effect"; no winner between the models.

## Gates

1. Stage 446's known answers for one network come out again exactly.
2. Second look: the shared patterns and own parts from eigenvectors and normal equations (same spaces within 1e-6), PC's p by ordinary regressions (1e-8), way 2's test on noise (below .05 in .035 to .065, below .01 in under .02).
3. False links of markers without a cause: a way that links more than .07 of them in a set is not read there.
4. No subject ID in anything that leaves the cluster.
If 1 or 2 fails nothing is read.

## Expected

The assistant: the first holds at 613 and narrowly or not at 177; the second fails.
Mine: way 1 CORRECTS FOR IT at 613 (75%), at 177 (45%); FINDS THE PLACE BETTER nowhere (90%); most of the gain is links to W; W holds more in the autoencoder's code (55%).
