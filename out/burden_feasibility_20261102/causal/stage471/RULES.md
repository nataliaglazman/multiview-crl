# Stage 471: how much of the scan's own look do the codes keep?

Natalia, 30 Dec 2026, 14:04:58 GMT: "can we test the contrastive codes for preserving scan informatino?" Read as: does a code still tell how its scan was taken (brightness, position, scanner, movement), which the other scan of the person can't show.
Written before any of the new networks saw a changed scan. No training, no cluster job; lab PC, with stage 439's ADNI scans and public scans. Nothing with a row a person leaves /data; ADNI codes stay in memory or in /data/natalia/stage471 and are deleted afterwards.

## Networks (2 mm, 512 numbers a scan, step 20,000, seeds 42, 1, 2)
- `one`: usual contrastive, one match (stage 333). `plain`: autoencoder (344). `untrained`.
- `big`: contrastive, one match and own-scan small matches from a second moved look (stage 420).
- `small`: the same small matches alone (stage 462). `auto`: autoencoder with the same small matches (stage 462).

## Test 1, changes made on purpose: stage 420's C2, unchanged
Each scan gets its own random brightness curve, or its own random shift (up to 3 mm) and turn (up to 3 degrees), with stage 420's random numbers. The paper's reader reads the change from that scan's code (R2; 982 people in five folds, scored on the 272 no network trained on; 1,000 resamples of people and networks). High means the code keeps it. Beside it: how far the code moves, and what the reading of the 253 measures loses.

**Question 1: does the whole-brain T1-FLAIR match make the code drop the look?** `big` minus `small`, for brightness (main) and for position, each with these words:
- DROPS IT: at most -.05, interval below 0, all three pairs below 0. KEEPS MORE: the reverse. ABOUT THE SAME: whole interval inside -.05 to .05. Else CAN'T TELL.

**Question 2: does contrastive keep less of the look than the autoencoder, with the same small matches?** `big` minus `auto`, same words.

Expected: brightness, question 1 ABOUT THE SAME (small about .73); question 2 CAN'T TELL or ABOUT THE SAME (auto about .70). Position near 0 for all three, as all learned to ignore moves from a second look.

## Test 2, real scans (described, no words): stage 439's programs
F = the false shift of the 253 readings when the same person is scanned while moving (MR-ART) or on another scanner (ON-Harmony), over the FreeSurfer measure's own spread (stage 439's `units439.py`). Networks: all six above.

## Gates; if one fails there is no answer
1. `one`, `plain`, `big` and `untrained` give stage 420's results again, both changes: each mean within .01.
2. New networks give the cluster's saved codes for five test people within 1e-3.
3. A second calculation of the answers from the saved group draws agrees within 1e-9.

## Limits
One brightness change, made by us, and no network trained on it. A change that can be read may move the code very little. Three networks each. The same 272 people have judged many tests here.
