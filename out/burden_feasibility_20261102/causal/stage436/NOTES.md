# Stage 436: do contrastive networks follow a person's real change between two ADNI visits better than autoencoders?

Rules: `RULES.md` (final 29 Dec 2026, 14:26 GMT, sha256 b30a499f…). Approved by Natalia, 29 Dec 2026, 13:24 GMT ("Run it"). One processor job, `burden-s436`, 27 minutes (14:53 to 15:20 GMT), no training.
Opened once, 15:20 GMT, after checks 1 to 3. Group results in `back/`; rows of people stay on the cluster (`adni/stage436/`). Nothing committed.

## In short

1. **Code (512 numbers): can't tell.** Contrastive .506, tuned autoencoder .450; lead +.057 [-.013, +.133], run pairs +.054, +.100, +.016.
2. **8 mm inner layer: no lead worth having.** .581 against .554; lead +.026 [+.007, +.048], run pairs +.024, +.031, +.025. The lead is above zero in every pair, but below the .05 fixed beforehand.
3. So second visits do not add a clear contrastive win to the paper. Described: with small matches in both kinds, the two are level (code -.020 [-.064, +.023]; 8 mm +.020 [+.001, +.040]).

Score = correlation between read and FreeSurfer change, mean of four measures and three runs, 157 people (brain 156, ventricle 157, hippocampus 145, lesion load 156). Intervals: 97.5% for the two answers and the averages, 95% elsewhere.

## Checks

1. Saved codes come back within 1.4e-05 of a number's spread for the 982 (.01 allowed), 15 trained networks. The 8 mm layer equals stage 432's within 2.5e-06 (said only, not a check).
2. First-visit R2, the 272 / new people: code, contrastive .778 / .778, tuned autoencoder .764 / .779; 8 mm .825 / .829 and .821 / .822 (.10 allowed).
3. The second program agrees to 1e-14.

## Correlations by measure

| | brain | ventricle | hippocampus | lesion load | average |
|---|---|---|---|---|---|
| **code** contrastive (333) | .530 | .756 | .520 | .220 | .506 |
| tuned autoencoder (353) | .526 | .792 | .374 | .109 | .450 |
| plain autoencoder (344) | .485 | .814 | .327 | .085 | .428 |
| untrained | .193 | .439 | .163 | .168 | .240 |
| contrastive, small matches (415) | .614 | .820 | .485 | .341 | .565 |
| autoencoder, small matches (420) | .646 | .851 | .475 | .368 | .585 |
| *333 minus 353* | +.004 [-.097, +.114] | -.036 [-.099, +.040] | +.146 [+.046, +.251] | +.111 [-.032, +.259] | +.057 |
| **8 mm layer** contrastive | .602 | .898 | .459 | .365 | .581 |
| tuned autoencoder | .577 | .870 | .427 | .343 | .554 |
| plain autoencoder | .434 | .866 | .361 | .133 | .449 |
| untrained | .500 | .813 | .360 | .326 | .500 |
| contrastive, small matches | .618 | .854 | .467 | .448 | .597 |
| autoencoder, small matches | .599 | .871 | .455 | .382 | .577 |
| *333 minus 353* | +.025 [-.005, +.057] | +.027 [+.002, +.065] | +.031 [+.001, +.065] | +.022 [-.014, +.058] | +.026 |

## Described only (none of this changes the answer)

- **Ridge alone:** the same to three decimals.
- **Lead of 333 over 353 in groups (code; 8 mm):** same scanner, 126 people: -.011 [-.068, +.051]; +.012 [-.004, +.028]. Scanner changed, 31: +.233 [+.067, +.401]; +.065 [+.022, +.114].
  Two years or more, 106: +.096 [+.013, +.182]; +.033 [+.011, +.056]. Less, 51: -.047 [-.110, +.044]; +.013 [-.019, +.044]. Outside the bank, 31: +.087 [-.046, +.233]; +.019 [-.017, +.052].
  The code's lead comes from the 31 people whose scanner changed. That is one split of several in few people: a lead to follow, not a finding.
- **Look-alikes:** none of the 157 resembles a training person (highest T1 correlation .745, line .80, no gap below it), so neither of stage 262's two pairs seems to be among them. The result without them is the result. The rules' sentence that they stay in was wrong.
- **Head size out:** 333 minus 353: code -.031 [-.097, +.048]; 8 mm +.007 [-.010, +.028]. All correlations fall (code .280 and .311; 8 mm .402 and .395).
- **Other FreeSurfer measures (253):** mean lead +.021 (code; ahead in 148, behind in 105) and +.015 (8 mm; 180 and 73).
- **Scanner change:** adds .6% (333) and .7% (353) to what FreeSurfer's change explains of the read change (8 mm .6%, .8%). The part of the read change that FreeSurfer does not explain is spread wider when the scanner changed: 1.16 times (333) and 1.58 (353) for the code, 1.35 and 1.50 at 8 mm.
- **Slope and R2** (brain, ventricle, hippocampus, lesion load): code 333 slope .52, .90, .38, .31, R2 .28, .57, .27, .05; 353 slope .46, .77, .26, .09, R2 .28, .63, .14, .01. 8 mm 333 slope .52, .88, .38, .36, R2 .36, .81, .21, .13; 353 slope .50, .86, .36, .35, R2 .33, .76, .18, .12.
- **People per arm** (25% slowing, 80% power, two years; brain, ventricle, hippocampus, lesion load): FreeSurfer 713, 196, 456, 613; code 333: 639, 432, 501, 2,101; code 353: 476, 274, 660, 880; 8 mm 333: 332, 228, 462, 688; 8 mm 353: 301, 219, 488, 648. A small number says the reading moves evenly, not that it is right.

## Looked up afterwards (29 Dec, after the answers were known; from the saved readings, no new job)

- **The changed-scanner hint does not hold up.** With head size taken out, 333's lead among the 31 people whose scanner changed is -.002 [-.187, +.269] for the code (run pairs +.023, -.016, -.013) and +.019 [-.024, +.094] at 8 mm (+.074, +.031, -.046). Without that step it was +.233 and +.065.
- Head size = FreeSurfer's ICV of the same visit; at each visit the measure minus a line on log ICV fitted on the 710; the reader is fitted on such values too.
- "Scanner changed" = maker, model or field strength in the T1's file differs; software is not looked at. 27 of the 31 changed model within a maker, 4 changed maker, none changed field strength.

## Limits

104 of the 157 are among the paper's 272. FreeSurfer's change is a noisy yardstick and reads the same T1. 2 mm, one data set, three runs a kind; the interval covers people, not runs.

## Files

`export_visits.py`, `score_visits.py`, `recount_visits.py`, `job_visits.sh`, `world_visits.py` (made-up data), `tested.sha256`, `older.sha256`, `go436.sh`, `wait436.sh`, `back/`.
