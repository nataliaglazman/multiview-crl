# Stage 431, third scoring, with stage 432's second program and stage 425's codes

**Needs Natalia's yes** (one more scoring job without a graphics card); the words will be in `approved_third.txt`. Nothing is sent before, and the project's assistant reads the code first. Rules 1 and 2, lines, people, folds, draws, networks and saved layers of `../NOTES.md` and `../../stage432/NOTES.md` are unchanged. The points below follow the assistant's note of 29 Dec, 13:46 GMT.

## Why

Both scoring jobs of 29 Dec, 13:18 to 13:42, were stopped by their own checks.
- **431:** exchanged people still read -.645 (C2). The corrected left-out formula counts on study means that are exactly gone. The reader cuts very long sets at 20 spreads after the means were taken out, and that brings a little of them back. Then the formula's smallest denominator is below 0 and the smallest penalty wins again.
- **432:** the second program read .15 and -.89 where the first read .309 and .240. Same slip: its last cut comes after the common mean was taken out. The first program's straight line takes the mean out itself and gave the older stages' readings back.
- The rehearsals could not show it: the made-up people had no far values.

## What is new

1. **Means last.** Each study's mean (432's second program: the common mean) is taken out as the very last step, after every cut and scaling, learned from the fitting people. For every set the smallest denominator (1 - own share - leverage) over people and penalties must be above 0, and the study means left must be below 1e-9.
2. **Every reading twice** in the first program: the straight line's penalty chosen by the exact left-out formula (main, as on ADNI) and chosen on people kept apart (five parts of the fitting people, study means learned without the part). The curved step is the same in both.
3. **Which one the verdicts use, fixed before any valid inner reading was seen:** the left-out formula, unless for any set a check of point 1 fails, or the two ways are more than .015 apart, or exchanged people read outside -.05 to .01 with it. Then the job does not stop: ALL verdicts, and the bias inside, are read with penalties chosen on people kept apart, and the first line of the output says so and why. If exchanged people then still read outside those lines, every answer is CAN'T TELL.
4. **Three parts that don't stop each other:** 432's second program and bias (`stage432/`), stage 425's codes (`older.json`, `older.txt`), 431 (`result.json`, `rule.txt`, then `bias.json`, `bias.txt`). A second program that differs doesn't stop the rest of its part either, but the part then ends with FAILED and its numbers are not confirmed.
5. **Order in 431:** contrastive, autoencoder and untrained of copy 42 and the exchanged people first, printed in `read.log` under FIRST LOOK; then the rest.
6. **The second program** makes both ways itself, checks the way the verdicts use, the two rules below, and stage 425's leads (small matches minus one match, autoencoder, 16 regions) for all four left-out studies.

Every check fails on a value that is not a number, and a reading whose left-out or kept-apart errors are not all finite stops its part. (The assistant's reading of the code, 29 Dec 14:07 GMT, found that with a whole study left out the empty column of that study gave such values; repaired before freezing.)

## Two more rules (the paper's thread; RULES_confirm.md, "Added 13:44 GMT")

Gain = R2 from both scans minus the mean of T1 alone and FLAIR alone.
- **(a) THE SECOND SCAN ADDS NOTHING TO THE CONTRASTIVE CODE:** the gain is at least .015 larger for the autoencoder's code than for the contrastive code, AND at least .015 larger inside the contrastive network than in its code, each in three of three pairs (every pair at least .015).
- **(b) WHAT THE CODE LEAVES OUT COMES MOSTLY FROM T1:** inside minus code (contrastive) is at least .015 larger from T1 alone than from FLAIR alone, three of three. GIF works on the T1 too, so this can't rule out that both share errors with the scan.
- If one fails, its sentence is told as a result about ADNI (gain of the contrastive code .000 at 1 mm and .005 at 2 mm, of the autoencoder's .031, inside contrastive .025 and .028; (b) .050 against .019).

**Seen before.** The one doing the work on this machine had seen the codes' readings from one scan in these people at 12:33:57 GMT, before the rules were written (13:44 GMT): contrastive .332 (T1), .296 (FLAIR), .346 (both); autoencoder .284, .254, .324. The rules' author and the project's assistant had not. So the code half of (a) is described, not tested; only the inner half and (b) are tested. The broken inner readings from one scan had been seen as well (contrastive .256 and .132).

## Not blind otherwise

Seen before this was written: 431's broken inner readings; the corrected SABRE and EPAD readings (finished before the job stopped; codes only, no cut); all of 432's first program (contrastive minus paired autoencoder +.069 [.059, .081], "IT IS THE MATCHING").

## Tests

`test_third.py` (against scikit-learn; far values; a whole study left out, both programs and both ways, exchanged people too; a NaN must stop a reading; the second version's slip must be caught by the denominators), `world431.py` and `world432.py` (made-up people with heavy tails and numbers that are flat in nearly everybody but far off in a few; 431 at full size: 1,354 people, 2 x 16,384 numbers), `rehearse.sh` (the job script itself).
