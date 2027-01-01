# Stage 476: a less hand-set fine-detail task: the T1-FLAIR pairs decide what the code must keep

Written 30 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`.

**Asked for by Natalia, 30 Dec 2026.** "can you think of a way that is less prescriptive to improve this" (the shared-detail model: stage 418, attempt 25). Then, to "write the rules for this as a new stage, run that check on the cluster and, only if it passes, train one network (seed 42) there and score it": "yes. what doy ou also think about using the network's inner layer - keeping the directions the scans share. or also matching small boxes across t1 and flair".

**Approved:** one check without training, and, only if it passes, ONE network (seed 42, about 1.1 GPU hours, at most 110 minutes) and its scoring. Nothing else.

**Small boxes across the scans** is stage 415 and is not run again: it read .311 (small boxes within a scan .321, plain match .266), and the matches were learned by heart (96% right in training people, 41% in others).

## What is hand-set now, and what replaces it

Attempt 25 (**P**, the present one): edges and blobs of three sizes and the brightness, averaged nearby; the 256 patterns that vary most between people; a fixed line to the other scan's 256.

**The pairs choose.** Two sets of numbers, one from T1 and one from FLAIR, each number at equal spread over the 1,121 training people. Find the pairs of directions, one in each scan, that agree best (regularised canonical correlation). How strongly the search is held back (one penalty for both scans) is whatever makes the pairs agree most in people left out: the sum of squared correlations. Each direction is then asked for at a strength equal to its correlation in people left out (made to fall steadily, never below 0). Directions that do not agree in people left out get no weight, so no number of patterns is set by hand; those that hold 99% of the strength are kept (at most 512, for the card's memory). No label is used.

Two candidates for what the numbers are:
- **F, random filters.** Stage 418's twelve random 3x3x3 filters at three spacings (draw 1), sign dropped, averaged nearby, and the brightness. No network has seen anybody, so "people left out" = five folds of the training people.
- **I, the network's inner layer** (Natalia's idea). The 8 mm layer of the finished plain contrastive network (stage 333, seed 42), averaged in the 256 boxes of stage 212. That network knows the training people by heart, so the penalty and the strengths are chosen on the people who are neither training people nor the 272 who are scored (about 159; no label of them is used). In a training the first network would stay fixed.

Described only: **H**, edges and blobs with the pairs choosing; **L**, random filters with attempt 25's old way of choosing; **F2**, a second draw of the random filters. They tell whether a gain comes from the filters or from the choosing.

## The check (no training, one processor job)

Scored: the numbers that a code would have to say, at the strength at which the loss would ask for them, in the 272 new people, unmoved scans.
- **SHARED:** stage 474's count of what the two scans share: pairs of directions found on the 710 training people of the reader, the sum of their squared correlations in new people. Turning directions up or down does not raise it. Three copies of one network differ by at most 5.
- **READ:** R2 of the 253 FreeSurfer measures, both scans, the paper's reader.
- Intervals: 1,000 resamples of the 272 people; for SHARED moved so that their middle is the value found.

**A candidate PASSES if both hold against P:**
1. SHARED is at least 10% higher, and the interval of the difference lies above 0.
2. READ is no worse: at most .005 lower, and the lower end of the interval lies above -.015.

**Which is trained:** nobody passes: STOP, nothing is trained. One passes: that one. Both pass: the inner layer only if it reads at least .010 better than the random filters with the interval above 0 or shares at least 10% more with the interval above 0 (and is not worse by the same line on the other); otherwise the random filters, which need no first network.

**Gates (if one fails, nothing is read until it is explained).** The people are 1,121 training, 272 scored, and the others are in neither. P's numbers are the ones attempt 25 was trained on (checksums). The version that runs on the card gives the same numbers as the one that made them (r at least .99 for every number, 20 training scans). Attempt 25's own code is read again at .319 and its count is 101 (within .002 and 1). The inner layer's network gives its saved code again.

## The training (only after PASS)

Attempt 25 in everything (seed 42, start, scans, moves, look-alike batches of 32, 20,000 steps, learning rate, usual match kept, one straight line a scan type from the standardised code, squared error, weight 4), but the numbers to say are the candidate's. They have spread 1 on average, so the task starts as large as attempt 25's. The last step counts. At most 110 minutes of a graphics card. It stops if a loss is not finite or if the match among 32 is below a half at step 2,500.

**Scored once, against attempt 25, seed 42 (272 new people):**
- **SHARES MORE:** SHARED of the code at least 10% higher than attempt 25's, interval above 0.
- **READS NO WORSE:** as rule 2 above. **READS BETTER:** at least .015 higher, interval above 0. **READS WORSE:** more than .005 lower with the interval below 0. Else CAN'T TELL.
- **WORTH TWO MORE COPIES** (to be asked for, not started): SHARES MORE and READS NO WORSE, or READS BETTER. Otherwise **NO GAIN: attempt 25 stays.**

**Described:** T1 alone, FLAIR alone; own parts and the faintest third; agreement (whole code; 64 directions); how well the T1 protocol is told from the T1 code (the scanner); the task's error in training people and in others; beside them, seed 42: plain match, small matches, own detail.

## Said before the results

1. **No edge by itself.** The autoencoder could be given the same task; it gained as much from hand-made detail. This stage does not test the lead.
2. **The reading will probably not rise:** every added task at 2 mm has stopped near .32. What could rise is how much the two codes share.
3. **More numbers can hold more.** F and I may keep more than 256 numbers. That is part of the recipe (nobody sets the number), and is said with the result.
4. **Both scans come from one scanner,** so what they share can be the scanner. The protocol reading shows it.
5. Two candidates have two chances to pass. The one that is trained is scored once.
6. The 272 people have judged many stages. One copy; two copies differ by .003 to .008 in R2.

**Expected (mine):** F passes on SHARED if soft holding back finds more shared directions than the 256 loudest (about even), and reads within .01 of P. I shares less than F, because the first network knows its training people by heart.
