# Stage 345: does a network keep 4 tiny spots, with and without 1 mm detail? (step 2 of the several-spots test)

Rules written on 26 December 2026, before any run of this stage. The user's OK: 26 December, 12:07 GMT, "Yes, train them" on "Train models on the scans with 4 tiny spots?"
(20 small networks of region g02, about 17 GPU hours, and the small CPU jobs they need). Step 3 (which method keeps the spots, about 51 GPU hours) and extra runs need their own OK.
No commits or pushes. Rules agreed in the private Claude Doc https://claude.ai/artifact/BhcFZtPuGvJTVRqrvk2qLj ; this file adds what the doc left open.

## Question
Stage 343 drew 4 spots, 3 mm wide, into region g02 of the real 1 mm scans. A reader with labels finds them in the sharp scans (T1 .61, FLAIR .86); after blurring to 2 mm it finds
fewer (T1 .36, FLAIR .79). Does a contrastive network, which gets no labels, keep them, and does the 1 mm detail help it?

## What is trained
- Stage 330's region network and recipe, unchanged: region g02, 32 units, window 96, shifts of 3 voxels, turns of 3 degrees, InfoNCE, 20,000 steps, saved every 2,000 (adni/stage330).
- The scans are stage 330's cuts with the 4 spots drawn in: voxels [88,93,65] [78,94,84] [84,101,74] [113,98,80] of the 192 grid; full amount T1 -.2193, FLAIR +.8947 (stage 343's
  place.json). A person's amount is Phi(standardised .6 volume + .8 own part), seed 343, the same in the four spots and in both scans.
- 20 runs: sharp (arm F16) or blurred to 2 mm after the drawing (B16), x batches of similar people (alike) or random ones (random), x seeds 42, 1, 2, 3, 4.
- Seeds pair sharp with blurred: the same start and the same order of people.

## Read
R2 of the amount's own part, brain volume given: the project's reader for ADNI codes (ridge, then an RBF kernel on what is left; 5 folds over all 1,552 people, seed 141), with volume as
a 33rd column. Scored on the 431 people that no network trained on (275 + 156). Stopping point of a run: the saved step with the lowest held-out loss.

**Kept** = a read of at least .40 from T1 AND from FLAIR.

## Verdict
The kind of batch with the higher mean read (sharp and blurred together, both scans) gives it. Interval: 95%, 1,000 draws of people and of run numbers (a run number is drawn for sharp and
blurred at the same time).

| Of 5 runs | Verdict |
|---|---|
| sharp kept in 4 or 5, blurred in 0 or 1, sharp reads at least .10 more and the interval is above 0 | 1 mm detail helps the model keep the factor |
| both kept in 4 or 5 | kept without 1 mm detail |
| both kept in 0 or 1 | lost either way |
| anything else | not settled: five more runs of the chosen kind, once, only if the user agrees |

## Gates (if one fails, nothing is read)
- P: the cuts equal stage 330's outside the spots; stage 343's labelled reader on the new files gives its four numbers within .001.
- M: before each run, stage 330's own gate on the cuts without spots.
- S: before each run, the windows with and without spots differ at the spots only, in the right direction, and no random shift or turn can move a spot out of the window.
- T: every run is whole, and its training loss at least halves (step 50 against the last).
- U: the untrained networks do not keep the amount.
- N: networks that never saw a spot (stage 330's g02 runs F16 seeds 42, 1, 2 and B16 seed 42) read at most .05.
- A second program (recount345.py: own reader, own people, own words) gives the same reads within 1e-6 and the same words.

## Described, not judged
The last step; each scan's count; each read as a share of the labelled reader's; the other kind of batch; the mean read at every saved step (late, or lost?).

## Known before the runs
- In blurred T1 even the labelled reader gets .36, below .40. So a blurred run can hardly keep the factor by this rule, and the first verdict would partly follow from the scans.
- "Lost" can mean "late": in the simulations batches of similar people needed 50,000 steps (stage 326). The read at every saved step shows whether it is still rising at 20,000.
- One spot size, one region, one dataset. The spots are drawn, not real disease. Any report must say that the single-spot version stopped first (stage 340).

## Expected, before any run
Lost either way 75%, not settled 15%, 1 mm detail helps 7%, kept without 1 mm detail 3%.

## Files and order
spots345.py (the cuts, the launcher, the curves), score345.py, recount345.py, trial345.py (made-up codes, known answers), mock345.sh (the jobs on made-up scans).
1. job_plant345.sh, a CPU job: the cuts with spots, gate P.  2. job_train345.sh, five V100 jobs, one per seed, the four conditions side by side (about 3 h 15 each).
3. job_score345.sh, a CPU job: the reads, the rules, the recount. run345.sh does the three in order. Cluster: adni/stage345/. Group results only come back; no subject ID.

## Record
- 26 December 2026: the rules above stood in this file at 12:37 GMT, before any run. Trials on made-up data passed (trial345.log; mock345.log for the spots and the training; mock345_score.log for the scoring job).
- Submitted: burden-s345-plant at 13:03 GMT; the five training jobs burden-s345-s42, -s1, -s2, -s3, -s4 at 13:05 GMT.

## Result (26 December 2026; out/rule.txt, out/result.json, out/logs/recount.log, out/control/)

**Verdict by the rules: LOST EITHER WAY.** All gates pass; the second program gets the same reads and words, no close calls. None of the 20 networks kept the amount (0 of 5 in each of the four conditions).

| | labelled reader T1 / FLAIR | networks T1 / FLAIR | kept |
|---|---|---|---|
| sharp | .61 / .86 | .00 / .00 | 0 of 10 |
| blurred to 2 mm | .36 / .79 | .00 / .00 | 0 of 10 |

1. The kind of batch for the verdict is random (mean read -.004; alike -.005): sharp minus blurred +.000 [-.001, +.002]; alike +.002 [-.002, +.007].
2. The read is zero at every saved step up to 20,000. "Lost" may still mean "late": longer training is untested, and stage 326's simulations needed 50,000 steps.
3. Added after the result (control345.py, job_control345.sh, one CPU job): the same reader finds brain volume in all 20 networks (.68 to .77 by condition; untrained .39 to .50), so the codes and the reader are sound.
4. Same control, seed 42 only, described: drawing the spots moves a code by .0005 (T1) to .003 (FLAIR) of the differences between people. That movement follows the amount (.82 to .94), but the anatomy hides it; even 64 times the movement would read at most .19.
5. So this test cannot say whether 1 mm detail helps a network keep such spots. Step 3 does not run (it needed 4 of 5 sharp runs to keep the amount). The single-spot version stopped first (stage 340).
