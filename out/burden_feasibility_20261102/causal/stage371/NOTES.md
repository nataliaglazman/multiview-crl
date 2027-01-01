# Stage 371: the loss comparison over all 253 brain measures

**Status:** rules written 27 Dec 2026, 13:30 GMT, before this stage's code, job or any score. The user chose "Run Part A" on 27 Dec 2026, 13:25 GMT, on the card "Run the test on all 253 brain measures?" ("One CPU job on the
cluster, about 2 hours on 16 cores, after I write and test the script. No training."). The project's assistant wrote the rules below. **Approved: one CPU job.** Not approved: Part B (refitting), any other job, commits, pushes.

**Why.** Stages 304 to 353 tested bias on 84 of FreeSurfer's 253 measures: those that earlier whole-brain codes read best. 35 are volumes inside the brain and only 1 is a cortical thickness. An outside review of the codebase
(26 Dec 2026) asked for all 253, each family counting alike.

<!-- RULES START -->
## Rules, as given by the project's assistant (word for word)

Question 1 (main): Se minus T40 (stage333 Se seeds 42,1,2 step 20000; stage353 T40 step 40000), bias, one scan, 2 mm. Question 2 (main): F16 (stage330 joined) minus R1 (1 mm whole-brain contrastive, own best step), bias, one scan and both scans. Others, reported beside: Se-Qe; R1e-P1e; ER-R_stop; ER-W16 (W16 one copy); F16 seed 42 - Ap seed 42 (one copy each); Se - 64 principal components (one copy). Reading (R2) reported for every comparison too. No causal graph test. ER is NOT compared with Se (6 mm against 3 mm shifts).

Method as stage 344: 982 people, same 5 folds and seed, scored on the 272; 100 studies per measure, true effect 1, draws seeded by measure name; gentler adjustment (a tenth of the penalty) counts, usual one shown beside; one scan = T1 and FLAIR scored apart then averaged; both = side by side; middle of three runs; 1,000 draws of people and runs, 95%.

New: the number that counts is the MEAN OF THE FOUR FAMILY MEANS (inside volumes 48, area 69, cortical volume 68, thickness 68); plain mean over 253 beside it; always show the 84, the other 169 and each family apart, and the bias left by each code as well as gaps. Comparisons with a one-copy code: resample people only, say "for this one copy", no verdict. Near-twins: 5 pairs inside the 982 (T1 r >= .80; method in stage353/tune353.py "closest"); run question 1 again with each pair in one fold. Bias rule: with the usual adjustment, mean absolute error of (bias with nothing adjusted x (1-R2)) over the 169 new measures, limit .04.

Gates, all checked before any comparison is opened: G1 checksums match those saved by the codes' own stages; G2 for arms already scored, the 84 repeat the saved bias and reading within 1e-6; G3 fourteen measures scored in a different chunk give the same numbers; G4 a code with its people shuffled leaves the no-adjustment bias within .02; G5 supplying the true measure leaves |bias| <= .02 on average in every family.

Verdicts (lines: bias .02, reading .01; above 0 is better for the first named): Real difference = gap at least the line and interval on one side of 0. No difference that counts = whole interval closer to 0 than the line. Clear but small = interval on one side of 0, gap under the line, interval reaches past the line. Cannot tell = anything else. Question 1 must also keep its verdict with twins grouped and move by less than .005; otherwise the twin-grouped version is the one reported.

Nothing is added or dropped after results are seen; anything noticed later is exploratory. Already seen before writing: R2 over all 253 for contrastive, region codes and an older autoencoder (lead .056 on the 84, .031 on all 253); no bias outside the 84; a rough guess of about .02 for the one-scan bias lead.

## How I carry them out (mine, written at the same time)

- **Names.** Se, contrastive at 2 mm; T40, stage 353's tuned autoencoder; F16, 16 regions at 1 mm; R1, whole brain at 1 mm; Qe, stage 344's autoencoder; R1e and P1e, contrastive and autoencoder at 1 mm, step 20,000; ER, 16 regions at 2 mm;
  R_stop, whole brain at 2 mm; W16, 16 whole-brain networks at 2 mm; Ap, region autoencoder at 1 mm, partner's step; "64 components", the scan's 64 principal components (stage 317's image_s0, as stored, 64 numbers a scan).
- **Scans.** Every comparison is computed with one scan and with both. Question 1's answer is the one-scan row; its both-scans row is printed beside it.
- **Words** go only to the mean of the four family means, for bias (gentler adjustment) and reading, and only where both codes have three copies. The 84, the 169, the families, the plain mean and the usual adjustment are shown with
  intervals and no word.
- **Chunks: 18.** 0 to 5 are the 84 in stage 344's own six chunks, so G2 compares like with like; 6 to 17 are the other 169.
- **G1.** Checksums as saved in: stage 344 (Se, R1e in its code; Qe, P1e in its log), stage 353's log (T40), stage 339 (F16), stage 328 (R1), the job files since stage 305 (ER, R_stop, 64 components). **No earlier stage saved one for W16 or Ap when
  it made them.** W16's is the one stage 366 used; Ap's is today's. For these two, G2 is the real check.
- **G2.** Largest distance over price, reading, bias (every adjustment) and spread, all resamples. The 64 components were scored on the 84 with both scans only (stage 323), so one-scan numbers have nothing to repeat. The bias with nothing adjusted
  must also be the same for every code (1e-6).
- **G3.** One measure from each of chunks 0 to 13, scored together, for Se and T40 (T1) and F16 and R1 (both scans). "The same numbers" = within 1e-5: stage 257 found that rounding can flip a tie between two settings of the reader, which moved a
  reading by up to 1.4e-6.
- **G4.** Se with its people shuffled, T1 and both scans; the mean of the four family means, gentler.
- **G5.** The mean over a family of each measure's own |bias|, gentler adjustment, at most .02 in each of the four. (The stricter reading. On made-up measures with 982 people it came out at .012, nearly all from drawing only 100 studies.)
- **Twins.** T1 scans at 2 mm, voxels that are not empty in at least half of the 982, correlation of .80 or more. Whatever pairs that finds are used, and the number is printed beside the 5 expected. The second person of a split pair moves to
  the first one's fold; everybody else stays. Se and T40, T1 and FLAIR.
- **Bias rule.** For each code, each of its runs: |bias found - bias with nothing adjusted x (1 - R2)| for each of the 169, averaged; then the middle of the runs. Holds at .04 or less. Shown for every code; one scan and both.
- **If a gate fails,** the job writes which one and its size, and no gap or code's bias is written or printed.
- A second program counts every gap again from the part files.

## Expected (mine, before any score)

Question 1: the one-scan lead stays on contrastive's side but shrinks: real 45%, clear but small 35%, cannot tell 20%. Question 2: regions leave less bias, real, one scan 85%, both 85%. The bias rule holds: 90%.

## Limits, named beforehand

- Three copies a model, or one. The same 272 people have judged many stages.
- The reader is not fitted again for each draw of people (Part B, not approved), so the intervals leave that out.
- Many of the 253 measures overlap: a cortical volume is roughly area times thickness.
- One measure at a time drives each simulated study.
<!-- RULES END -->

## Added after the rules

- 27 Dec 2026, 13:37 GMT: after the rules were fixed and before the job, the saved reading scores (R2, stage 313) of the 1 mm pair R1, P1, P1t on all 253 were read out for Natalia; no bias number was seen. No rule changed. (The same table also shows stage 305's older 2 mm pair and stage 333's Se, reading only.)
- 27 Dec 2026, before the job was submitted: for the user's question I also split the saved READING scores of the region codes (stages 330 and 350) into the 84 and the other 169 (one scan): F16 .444 / .212, R1 .418 / .168; ER .431 / .199, R_stop .396 / .154. No bias number was opened, and the rules are unchanged.
- 2026-12-27 14:25: job burden-s371 submitted at 14:24:55, once, after the trial passed (trial.log). It passed G1 and found 5 near-twin pairs among the 982.

## Result (read 27 Dec 2026, 16:29 GMT; out/rule.txt, out/result.json, out/recount.log)

**Over all 253 measures, with the four families alike, regions leave less bias than the whole brain with one scan and with both. The contrastive lead in bias over the tuned autoencoder is clear but small with one scan, and none that counts with both.**

Job burden-s371, 14:24 to 16:28, no interruption seen in the log. All gates pass (G2 6.4e-13; G3 5.0e-16; G4 .633 against .639 and .640; G5 .009 to .012). The second program gets the same 432 numbers and 32 words. 5 near-twin pairs, as expected; putting them in one fold changes no word and moves question 1 by .0007.

| first minus second (above 0: first better) | scans | bias, gentler | reading |
|---|---|---|---|
| Q1: Se - T40 | one | +.017 [+.003, +.027] clear but small | +.057 [+.032, +.074] real |
| | both | -.001 [-.013, +.012] no difference that counts | +.030 [+.006, +.049] real |
| Q2: F16 - R1 | one | +.047 [+.040, +.064] real | +.035 [+.023, +.059] real |
| | both | +.051 [+.042, +.069] real | +.051 [+.038, +.077] real |
| Se - Qe | one | +.021 [+.014, +.029] real | +.046 [+.032, +.059] real |
| | both | +.003 [-.005, +.012] no difference that counts | +.017 [+.005, +.031] real |
| R1e - P1e | one | +.021 [+.011, +.027] real | +.049 [+.029, +.059] real |
| | both | +.004 [-.009, +.012] no difference that counts | +.020 [-.003, +.034] cannot tell |
| ER - R_stop | one | +.052 [+.042, +.062] real | +.038 [+.021, +.058] real |
| | both | +.062 [+.051, +.072] real | +.067 [+.054, +.080] real |

1. The regional gain does not rest on the 84: +.045 there and +.050 on the other 169 (one scan, 1 mm).
2. The contrastive lead in bias rests partly on the 84: +.029 there, +.011 [-.002, +.019] on the other 169 (described only).
3. Three gaps lie within .003 of the .02 line (+.017, +.021, +.021): do not read much into their different words.
4. The bias rule (usual adjustment) holds on the 169 for all twelve codes: errors .011 to .023, limit .04.
5. Thickness is adjusted worst by every code: the best leaves .461 of .613.

**Limits.** The same 272 people as in earlier stages. ER is not compared with Se. Pairs with W16, Ap or the 64 components have one copy: no verdict. The part files (1,001 resamples) stay on the cluster.
`explore/` holds the plot made for the user before the job (reading against structure size; no bias number).

<!-- PART B START -->
## Part B: rules, as given by the project's assistant (27 Dec 2026, 16:47 and 16:57 GMT; approved by Natalia at 16:57)

What Part B is: only main question 1 (Se minus T40, three runs each), one scan (T1 and FLAIR scored apart, then averaged), the gentler adjustment, all 253 measures, mean of the four family means.
- 100 resamples of people, drawn with replacement, separately within the 710 and the 272. Se and T40 always use the same resample.
- Everything is fitted again in each resample: the scaling of the codes, the choice of penalty, the adjustment models and the 5 folds. All copies of a person stay in one fold.
- 20 studies per measure, the first 20 of Part A's 100. Treatment and outcome are drawn before the resampling, so copies of a person keep the same values.
- Each resample also draws the three training runs again, in the same way as Part A's intervals do.
- Wherever people are left out to choose the penalty, all copies of a person are left out together.
- Interval: Part A's gap plus or minus 1.98 times the standard deviation of the 100 gaps. If it is wider than Part A's [.003, .027], it replaces it, and the verdict is read again with Part A's own function. The gap itself stays Part A's.
- Checks that run first and stop the job if they fail: (a) with the original people and all 100 studies it gives Part A's gap to within .000001; (b) no person is ever in two folds; (c) a code with its people shuffled leaves the bias that nothing adjusted leaves, to within .02.

## Part B: how I carry them out (mine, written before any real code was read for it)

- **Copies.** A resample is held as the distinct people with the number of times each was drawn, as weights. That is the same least squares as on the copies, and residual / (1 - leverage) is then exactly the error of all of a person's copies
  when they are left out together. Part A leaves out one person at a time by the same formula, so with everybody once the two are the same.
- **Folds.** Part A's own function deals the distinct people into five folds, so each resample has its own folds, and the original people get Part A's.
- **Penalties.** As in Part A: one ridge penalty (17 values) and one kernel width and penalty (7 x 6) per study, chosen for the outcome, used for treatment and outcome, each penalty times a tenth. The kernel stage is fitted to
  what the ridge stage leaves; leaving a person out there does not fit the ridge stage again, in Part A or here.
- **Runs.** Resample b uses the first 100 rows of Part A's draws of runs (fair344.AGAIN, seed 344). As in Part A, both codes take the same three places in their own lists of runs, though their runs are not paired.
- **First 20 studies.** All 100 are drawn, then the first 20 kept; drawing only 20 would give other numbers.
- **"Wider"** means the whole width, high minus low (.0242 in Part A; an SD above .0061 is wider). Part A's interval is lopsided (.014 below the gap, .010 above) and Part B's is not, so a wider one can still have a higher lower end. It replaces Part A's all the same.
- **Check (c)** uses Se with one scan, on the original people and on resample 0, because copies split between folds would only show in a resample. **Check (b)** counts folds per person over the copies of all 100 resamples.
- **What can come out.** The gap stays .0169, under the line, so "real difference" cannot. An SD of .0086 or more gives "cannot tell"; anything smaller leaves "clear but small".
- Near-twins are not grouped: Part A reported the standard folds.
- The SD without drawing the runs again, and the mean of the resamples' gaps, are printed beside, described only.

## Part B: limits, named beforehand

- The networks are not trained again for each draw of people. An SD from 100 resamples is itself uncertain by about 7%.
- A resample holds about 63% of the people, so its codes are read a little worse than Part A's; this may widen the interval. Twenty studies instead of 100 add a little noise as well.
<!-- PART B END -->

Part B was prepared and rehearsed on made-up people only (trialb.log), 27 Dec 2026, 16:47 to 17:25 GMT. No real code was read for it. It waits for the assistant's read-through before the one submission.

Part B: job burden-s371b submitted once, 2026-12-27 17:28:44, after the assistant's read-through.

## Part B: result (read 27 Dec 2026, 18:31 GMT; backb.N28X/partb.txt, partb.json)

**The interval is not wider, so Part A's stays: contrastive minus the tuned autoencoder in bias, one scan, 253 measures, +.017 [+.003, +.027], clear but small.** The job ran once, 17:28:54 to 18:30:44 GMT.

- Checks: gap on the original people -6e-14 from Part A's; nobody in two folds; people shuffled, bias within .008 (original) and .012 (first resample) of nothing adjusted.
- Everything refitted in 100 resamples: +.0169 [+.0049, +.0289], SD .0061 (.0049 with the runs as they are). Distinct people per resample 595 to 647, mean 621, of 982.
- **The rule was met narrowly:** the whole width is .0240 against Part A's .0242, and an SD from 100 resamples is itself uncertain by about .0004. The word does not hang on it: with the refitted interval it is "clear but small" too.
- Described only, noticed after the result: the resamples' gaps have mean +.0105, under the .0169 on all people; their middle 95% runs from -.0001 to +.0238, and 3 of 100 are 0 or below. Each resample holds about 621 distinct people, so a smaller
  gap may come from fitting on fewer; this was not tested. The rule centres the interval on the full-data gap.
- Exploratory plots and scores of the parcel model with both scans: `explore/parcels_both/NOTES.md`.
- Described after the result, from the same resamples (`backb.N28X/described_after.txt`; full data uses 100 studies a measure, the resamples 20). With the runs as they are the gap is still smaller, +.0107 (SD .0049), so drawing the runs again does not explain it.
  Bias left, full data to resamples: contrastive .4370 to .4486, autoencoder .4539 to .4593. Both adjust less well, the contrastive code by more. Gap on the 84: +.0191 (SD .0096), full data +.0293; on the other 169: +.0054 (SD .0058), full data +.0107.
