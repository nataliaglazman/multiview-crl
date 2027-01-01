# Part AA (the coordinator's words, relay of 13:54:03 GMT, 29 Dec 2026, copied word for word before anything of it was read)
READING 1 (253 measures, 272 new people, both scans; T1 alone and FLAIR alone described): your repaired reader (scanner, protocol, site, brain mask, age and sex as columns of the model, their share per person counted in the left-out error, taken out last). Six pairs at 1 mm, three at 2 mm, with their untrained starts; code and 8 mm layer.
READING 2 (300 shared patterns, 431 new people): parts R, X and Y again with one change: from each side of each pattern the average of the person's site and protocol is taken out, learned in the 1,121 TRAINING people only and shrunk by n/(n + 5), as in blind418. The features stay as they are.
Rules (reading 2: group .4 to .6)
- aa1: in reading 1 contrastive's lead inside is at least .03, interval above 0, ahead in 6 of 6 pairs at 1 mm, and the same with 3 of 3 at 2 mm.
- aa2 (codes, one scan says the other's side): ahead in at least 8 of 9 pairs, and at least half of the lead is left at both sizes (.018 at 1 mm, .027 at 2 mm), intervals above 0.
- aa3 (inside, both scans against the mean of the two sides, part R): lead at least .05 in 3 of 3 at 2 mm.
- aa4 (inside, one scan says the other's side, part X): lead at least .025 in 3 of 3 at 2 mm.
Predictions: all four hold, the leads fall by a tenth to a quarter.
Described: how much of the spread of each of the five groups site and protocol explain; the straight-line agreement of the two sides per group after they are out; for every reading the mean of scrambled people and how often the smallest penalty wins, and those two for blind418 as well (yes, please, in this job).
Each reading must first repeat the known number with nothing taken out.
---
No such reading of the inside existed (looked for at 13:55 GMT): the repaired reader had only been used for stage 384's regions and stage 418's codes.
Settled before reading (scanner_bends.py):
- The repaired reader needs every column, so it reads stage 384's people who have them all, five folds among them, scored on those of the 272 who are among them (their number is printed). Beside it, in the same people with the same reader, only the ones as a column: "nothing taken out". A lead "falls" against that.
- aa1's lead: mean over the pairs, 253 measures weighted as always, interval over the scored people (1,000 draws, readers not refitted).
- Reading 2: protocol first (each side its own scan type's), then site, as blind418.clean. Halves, reader, penalties, scaling, groups as in parts R, X and Y; the mean of the two sides is made from the cleaned sides. The groups are those of before (agreement on the moved scans). DIFF is read too, described. The features keep their scanner. So in reading 2 a code can't gain by knowing the scanner, unless the average learned in the training people misses part of it.
- Known numbers first: 8 mm layer at 1 mm against stage 406's saved readings and at 2 mm .309/.246 within .002; part R's inside, and part Y's rows (1 mm and 2 mm, OTHER) within .005; blind418's saved readings within .001.
- "Smallest penalty": share of targets (over folds or halves) for which the first ridge penalty of the grid won.
- Scrambled people: the numbers of contrastive, seed 42 (code and inside) given to other people; the columns and targets stay.
Known limits: the 8 mm layer was picked on the 272; averages learned in the training people miss sites that have no training people; motion and scanner drift aren't in the columns.
