# Stage 431, second scoring

**Approved:** Natalia, 29 Dec 2026 12:43:00 GMT, "Run the corrected job" (`approved_second.txt`): one scoring job without a graphics card. The rules, lines, people, folds, draws, networks and saved layers of `../NOTES.md` are unchanged. This file says only what is corrected.

## Why

The first scoring (29 Dec, 12:33) said "NOT CONFIRMED" for both rules, but its readings of the inner layers are broken:
- with people exchanged inside their study the 8 mm layer read -.645; it should be about 0. Check C2 asked only for "at most .01" and let it pass;
- the straight line took the smallest penalty of its grid in 80 to 93% of the 8 mm readings.

**Cause.** Each study's mean is taken out of numbers and volumes, learned from the fitting people. The penalty is chosen by leaving one person out, but the formula did not count those means. The other people of a study then give away the left-out person (their values add up to zero). With more numbers than people, the left-out error falls to nearly nothing as the penalty goes to zero, so the smallest penalty wins whatever the numbers hold.

**Made-up data of the same size** (1,350 people in four studies, 16,384 numbers): penalty chosen on people kept apart .385, first scoring's way .231, corrected .385; people exchanged -.001, -.370, -.001. Without study means the old way is right (.385).

**What it touches:** the 8 mm, 4 mm and last layers, the bias inside, and "do they add to each other". Not the codes of stage 425 (1,024 numbers for about 1,080 people: the smallest penalty was never chosen, and .346 and .324 come out again). Not stage 406, 418 or 432 on ADNI: only one common mean is taken out there and the formula counts it; the smallest penalty was chosen in 0 to 3% of the 8 mm readings.

## What is changed

1. The left-out errors of the straight line count the share of each person's own value in the study mean (`two_steps`, `together`). It is the exact formula, with nothing to choose. The curved step is unchanged. Codes are read with the same reader; the check against stage 425 uses the old one.
2. The bias inside uses the same corrected choice.
3. **C2** now needs the exchanged people to read between -.05 and .01. **C4 (new):** the share of smallest penalties in the 8 mm readings is printed and flagged above half. It does not stop the job: on made-up people with much noise .45 of them were the smallest and penalties chosen on people kept apart gave the same readings (.0004). The stop is point 4.
4. The second program also reads everything with penalties chosen on people kept apart (five parts of the fitting people), and says how far the two ways differ; more than .015 for any network counts as DIFFERS and stops the job.

**Not blind:** the broken numbers (inside .335, .179, .314) were seen before this was written. The correction follows from the made-up data.

## Added: stage 425's readings of a whole study (described, in no rule)

Asked for by the project's assistant (12:43 GMT) and named on Natalia's card. Stage 425 also read each study with a reader fitted on the other three. With SABRE left out only 646 people fit 1,024 numbers, with EPAD left out 1,003, so the same fault is likely there. For all twelve codes of stage 425 (small matches n, one match c, autoencoder a, 16 regions r; copies 42, 1, 2), with stage 425's own grid of penalties:
- each study read by the other three, penalties chosen the first way (this must give stage 425's saved readings within 1e-6: **C5**) and the corrected way; the leads n minus a, c and r with intervals; the share of smallest penalties;
- the usual five folds both ways. If the mean of any kind moves by more than .003, it is said.

## Test against a standard program

With one study, the corrected straight line must choose the same penalties and give the same predictions as scikit-learn's `RidgeCV` with an intercept (`test_second.py`).
