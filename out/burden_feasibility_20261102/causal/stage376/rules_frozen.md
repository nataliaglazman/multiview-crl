<!-- RULES START -->
## Rules (27 Dec 2026, written before any bias number of a joined code)

**Codes**, all 1 mm, saved by stage 375 (`adni/stage375/joined`, checksums in `codes376.json`). Components were fitted on the 1,121 training people only.

| name | code | numbers per scan | runs |
|---|---|---|---|
| F | 16 big regions | 512 | seeds 42, 1, 2 |
| FF | F + a second copy of F | 1,024 | 42+1, 42+2, 1+2 |
| FS | F + 64 small regions cut to 512 (one copy) | 1,024 | F of seeds 42, 1, 2 |

Each big copy takes its turn as base.

**Test.** Stage 371's, by its own functions: 982 people, five folds, scored on the 272 no network saw; 100 simulated studies a measure with a true effect of 1; the gentler adjustment (a tenth of the penalty). One scan = T1 and FLAIR scored apart, then averaged. Both scans = side by side.

**Main number.** Gain = bias left by FF minus bias left by FS, over all 253 measures. The mean is stage 371's: the mean of the four family means (volumes, area, cortical volume, thickness). The plain mean over the 253 is printed beside it and decides nothing. A code's value is the middle of its three runs. Interval: stage 371's, 1,000 draws of the 272 people and of the three runs, the same draws for both codes (runs paired in the table's order).

**Rule**, for one scan and for both scans, each with its own word:
- **"less bias"**: gain at least .02 and the whole interval above 0;
- **"no gain worth having"**: the interval's upper end below .02;
- **"can't tell"**: anything else.

**Checks. If one fails, no comparison is computed, nothing is changed, and the user is told.**
1. Every code file is the named one, with the same people in the same order.
2. F, scored again, repeats stage 371's saved F16 numbers for all 253 measures and all three ways of using the scans, within 1e-6. The bias with nothing adjusted is the same for every code.
3. Made-up data of the real size (982 people, 512 + 512 numbers, 28 measures, three runs): a second block with extra signal must get the word "less bias" against a second copy; a second block of pure noise must not leave less bias than the base alone (gain of base + noise over base below .005).
4. The same on real codes: F (seed 42) + the small regions of other people must not leave less bias than F (seed 42) alone (gain below .005, one scan and both).
5. Both main numbers counted again by separate code: from the part files (within 1e-9, same words), and fitted again from the codes by a reader written anew (gain and both ends within .001, same words).

**Reported only; none of it decides anything:** the 84 and the other 169 measures; the four families; the 12 medial temporal measures and hippocampus volume as confounders; ventricles; lesion load; the usual adjustment; F alone; the small regions at full length (2,048) against three big copies; F + public features (512); all three together (1,536) against three big copies; the mean of the runs in place of the middle; the bias rule (bias with nothing adjusted x unread share, usual adjustment, mean absolute error at most .04) for every code.

**Expected.** Reading rose by about .01 over all measures and by .03 on 12 of them, so the bias rule gives about .01 less bias. One scan: "no gain worth having" 75%, "can't tell" 20%, "less bias" 5%. Both scans: 85%, 12%, 3%.

**Limits known beforehand.** One copy of the small regions, so their training noise is not in the interval. The same 272 people as stages 330, 371 and 375. The reader is not fitted again for each draw. Simulated studies with one confounder at a time.
<!-- RULES END -->
