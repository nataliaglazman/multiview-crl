# Stage 430: how small should the small matches be? (2 mm, whole brain, contrastive)

Claimed 29 Dec 2026 10:36 GMT. Rules written before any training or reading of this stage; the time of freezing is in `frozen_at.txt`.
**Approved:** Natalia, 29 Dec 2026 10:43:18 GMT, chose "Test the box sizes" on the card "Also test tonight how small the small matches should be?". Beside it: "Twelve networks at 2 mm: 64, 1,024 or about 4,500 boxes instead of 256, and one version without what all boxes share. About 10 GPU hours tonight, then one job without a GPU." Set-up and rules: the project's assistant, 29 Dec 10:33 GMT; at most 12 GPU hours in all, repeats after a crash included; after stage 428's networks. Nothing more is covered.

## Question

Stage 415: a code of 512 numbers a scan that must answer 256 small T1-FLAIR matches reads .311 at 2 mm, one with a single match .266. Would smaller or larger places do better? And does each place do better when what all places of a person share is taken out of it?

## The networks

Stage 415's network and trainer, unchanged: 2 mm, 512 numbers a scan, moves of up to 3 mm and 3 degrees, seeds 42, 1, 2, 20,000 steps, one T1-FLAIR match at weight 1, the small matches at total weight 4 as a mean over the boxes, 8 numbers a box, temperature .1. Only the boxes change:

| name | boxes | a box |
|---|---|---|
| **64** | stage 212's own 64 (k-means on the voxels' places) | a cube of about 33 mm |
| 256 (stage 415, not trained again) | stage 212's 256 | about 21 mm |
| **1024** | 1,024, the same k-means, voxels and seed | about 13 mm |
| **cell** | every 8 mm cell of which at least half lies in those voxels: 4,561 | 8 mm |
| **avg** | the 256, but the mean over the 256 boxes of a person's box features (32 numbers) is taken out of every box's features before the linear map that gives the answer; the questions are unchanged | about 21 mm |

Twelve networks. Order: 1024, 64, avg, cell.

## The reading

As in stages 415 and 428: R2 of 253 FreeSurfer measures, four kinds counting alike, codes of both scans, the paper's reader, 982 people in five folds, scored on the 272 people that no network trained on; 95% interval over people and seeds, 1,000 draws; step 20,000.

1. **SMALLER BOXES HELP:** 1,024 boxes read at least .015 more than 256, interval above 0, all three pairs ahead. **THEY DON'T:** the whole interval lies below .015. **CAN'T TELL** otherwise.
2. **THE FINER THE QUESTION, THE MORE THE CODE KEEPS:** the reading rises from one match to 64 boxes and from 64 to 256, each interval above 0. **NOT SO: A STEP GOES DOWN** if the interval of a step lies below 0. **CAN'T TELL** otherwise.
3. **TAKING OUT WHAT ALL BOXES SHARE HELPS:** avg reads at least .015 more than 256, interval above 0, all three pairs ahead. **IT DOESN'T:** the whole interval lies below .015. **CAN'T TELL** otherwise.

One try: no other box, weight or step after seeing this. Four variants are read on the 272 people who already judged stage 415, so a winner needs new people before anything leans on it.

## Gates (if one fails, nothing is read)

- **P, once for each seed:** this stage's program with stage 415's own 256 boxes gives the first 500 steps of its saved run within .005 or 2%, and its held-out loss before training within .002.
- **T:** settings equal stage 415's run of the seed; its setting stands in the log; 11 evaluations; finite.
- **R1** people, runs and steps as named; **R2** the nine older readings of stage 415 and the three of stage 420's autoencoder with small matches come out again within .0001; **R3** finite; **B1** their bias comes out again within .0005.
- `recount430.py` counts the answers again without sharing code.

Each job says whether its network trains normally (stage 428's four signs). If not, the project's assistant is told at once.

## Described only, no word depends on it

The cell setting; stage 420's autoencoder with own-scan small matches as one more arm, read again in the same run; bias left (gentler, usual) and how many of 245 measures have it at least halved, for every arm; the four kinds, ventricles, lesion load; how often a small match is right among 32 people, for training and validation people; right partners on the usual match; each scan alone.

## Plain explanations, named before the results

1. **Size, number and pull change together.** With more boxes each one is smaller, more numbers are asked for (512 to 36,488 a scan), and each box pulls less, because the weight is a mean. Rules 1 and 2 cannot tell these apart.
2. **The scans move apart.** T1 and FLAIR are moved separately by up to 3 mm and 3 degrees. For an 8 mm cell that is a large part of its tissue; for a 33 mm box it is little. If small places do worse, this is the first suspect.
3. **More weights learn by heart sooner.** The question's map grows from .3 to 19 million weights a scan. The right picks of training against validation people show it.
4. **Right picks are not comparable as a goal:** a larger place holds more to tell people by.
5. **avg** also takes out real differences of the whole brain (contrast, overall thinning). If it reads less, that is one reason.
6. **Why finer questions would help is not answered here.** Another thread found that small matches do not bring back whole-brain patterns on which T1 and FLAIR half agree (.272 against .279 for the usual network). So we may say "finer questions read more", not "because fewer loud things compete".
7. Three copies: an interval over three copies is too narrow, so rules 1 and 3 ask the pairs too.

## Scored apart from stage 428

Stage 428's scoring is frozen, does not know these arms and gives its answer in the evening. This stage's scoring reads codes with the same function (stage 420's `read`) and must first get stage 415's nine and stage 420's three older readings again, so the two can be set side by side.

## Cost

Stage 428's jobs take about 2,650 to 2,800 s. 64, 1024 and avg should take the same; cell more (its averages alone are about 20 times stage 415's): not measured on a graphics card. Each job stops for good at 4,500 s over all its starts (cell: 6,600 s). About 10 GPU hours; the watcher sends a job only if the hours used, plus one for each job under way and for the new one, stay within 12.
