# Stage 376: does the combined code (big + small regions) also leave less bias?

One CPU job on saved codes. No training. The user, 27 Dec 2026 18:39 GMT, chose "Yes, run the bias test" on the card "Test whether the combined code also leaves less bias?" (its text: "One cluster CPU job on saved codes, about 2 hours. No GPU and no training. I bring back the result before anything else."). Not covered: a GPU job, training, copying per-person data off the cluster, commits, pushes, a second job with other rules.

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

## Before submission (27 Dec 2026 19:29 GMT; no real code scored)

- The rehearsal's check 3 failed on made-up data at 19:07: noise beside the base alone "gained" +.0057 [-.017, +.018] against the limit of .005 (rehearsal_failed.log). The signal half passed (+.311 [+.285, +.334]).
- The same noise test in 12 other made-up worlds, one run each (noise376.py, noise376.out): mean gain -.0016, SD .0093, range -.0142 to +.0177; 3 of 12 above .005. So the limit is inside the scatter of the test.
- Nothing was submitted. The user was asked at 19:29 whether the noise limit of checks 3 and 4 may become "must not get the word 'less bias'" (gain at least .02 and interval above 0). The frozen rules are unchanged until they answer.

<!-- AMENDMENT START -->
## Change to checks 3 and 4 (27 Dec 2026 19:31 GMT): the limits for noise

**Why, and when.** The first limit for noise (a gain below .005 in one made-up group, and the same for one shuffle of real codes) failed in the rehearsal, on made-up data. In 12 other made-up groups it lay inside the scatter of the test. The change was made after that failure and before any real score. The project's assistant set the new limits (19:29 GMT); it replaced a looser one that I had proposed. The old text stays above, unchanged.

**In place of the noise half of check 3, on this PC before the job is submitted:** 20 new made-up groups of the real size (new seeds; not the 12 already looked at), one run each. Base + pure noise against the base alone, and base + useful signal against the base alone. Passes if the mean gain from noise is within .005 of zero, at most 1 of the 20 noise gains meets the rule for a real gain (at least .02 and the 95% interval above 0; people drawn again), and the signal meets it in all 20. The signal half of check 3 stays in the job as it was.

**In place of check 4, in the job:** F (seed 42) + the small regions of other people against F (seed 42) alone, five different shuffles, shuffled among the 710 training people and among the 272 scored people separately; all 1,000 resamples. For one scan and for both scans, each: the mean gain of the five is below .01, and at most one of the five meets the rule for a real gain. Every shuffle is reported.

If either fails, the job is not submitted or stops, the user is told, and no limit is changed again. Everything else in the rules stands.
<!-- AMENDMENT END -->

sha256: rules 76b087bf3e2329192ec9b2878fa08f60f1e9cad235f8b2b409f6adf17e0fbcb9 (unchanged since 18:42); this change 5842b56cd69404a774558324873b5131771dba2d756252b2110a5576436364a0.

**The 20 new made-up groups (19:58 GMT, groups376.json): pass.** Noise: mean gain -.0027, range -.0170 to +.0080, none of 20 meets the rule. Signal: +.274 to +.370, all 20 meet it.

**Submitted once, 27 Dec 2026 20:35:45 GMT** (`burden-s376-score`, go376.sh). Before it: the job script rehearsed on made-up people up to the joined parts, then join, recount, verdict and test376.py run on those parts, the arms not yet rehearsed stood in for by copies of FF and FS. The separate refit agreed with the scorer within 3e-15.
The rehearsal ended 20:50 GMT: JOB DONE, every check passing on made-up people (rehearsal.log).

## Result (job 20:35:57 to 22:59:45 GMT, 27 Dec 2026; back/rule.txt, back/result.json)

**Every check passes.** F repeats stage 371 exactly (largest distance 0). Five shuffles of real codes: other people's small regions add bias, one scan -.0120 (-.0088 to -.0136), both scans -.0180 (-.0155 to -.0194); none meets the rule. The refit agrees within 5e-14.

| | gain of big + small over big + second copy | verdict |
|---|---|---|
| one scan | **+.0081 [+.0037, +.0119]** | **no gain worth having** |
| both scans | **+.0087 [+.0043, +.0132]** | **no gain worth having** |

Plain mean over the 253: +.0080, +.0087. Each base: +.0070 to +.0098. The gain is real but under half of the .02 line. Bias left (nothing adjusted .633): F .389 / .377, FF .380 / .374, FS .372 / .365.

**Reported only, no verdict (one scan / both scans):**
- FF - FS: 12 medial temporal measures +.036 [+.019, +.048] / +.041 [+.023, +.053]; hippocampus volume +.032 [+.012, +.055] / +.040 [+.015, +.067]; the 84 +.006 / +.008; the other 169 +.010 / +.009; ventricles -.005 / -.002 (intervals over 0); lesion load +.016 [+.001, +.036] / +.011 [-.007, +.036].
- Usual adjustment, FF - FS: +.001 [-.001, +.003] / +.005 [+.003, +.007].
- F - FS: +.016 / +.012; F - FF: +.008 / +.004.
- Small regions at full length against three big copies: +.018 [+.013, +.022] / +.016 [+.010, +.020]; ventricles worse (-.012).
- **Public features beside the big regions, against a second copy: +.023 [+.019, +.028] / +.034 [+.029, +.039]**; F - FV +.031 / +.037. All three against three big copies: +.029 / +.032. All three against big + small: +.022 / +.026. This comparison had no rule beforehand; it is a lead, not a finding. The features come from a network trained by others on many more brains.
- Bias rule: holds for all seven codes (errors .024 to .036, limit .04).

**What could still be wrong.** One copy of the small regions. The 272 people were used by stages 330, 371 and 375 too. The reader is not fitted again for each draw. One confounder at a time, simulated studies. The medial temporal gain repeats stage 375's reading gain on the same people, so it is not fresh evidence.

## Triple check (27 Dec 2026, 23:15 to 23:23 GMT; check376.py, check376.txt; nothing refitted, no job)

**The verdict stands.** New code, reading only the saved group-level parts: +.0081 [.0038, .0123] and +.0087 [.0043, .0136]. Runs drawn apart, mean of the runs, people only, any pairing of the runs, any of the four penalties: the upper end is always below .02.

**Corrections to what was reported:**
- "The small regions look useful only when the confounder sits in the medial temporal lobe" was too strong. The gain is largest there (+.036 / +.041), but without those 12 measures it is still +.0066 [.0031, .0099] / +.0075 [.0036, .0112]. 36 / 33 of the 253 measures gain at least .02 with an interval above 0; 27 / 25 of them lie outside the 12. Picked after the fact, so partly chance.
- "No gain worth having" is about the small regions cut to 512. At full length (2,048) against three big copies: +.018 [.013, .022] / +.016 [.010, .020]; lengths differ (2,560 against 1,536).
- The gain depends on the adjustment: the usual one gives +.001 / +.005, a hundredth of the penalty +.012 / +.011.

**Open:** the public features alone were never scored for bias, so nobody knows whether our big regions add to them. 710 of the 982 people who fit the readers also trained our networks (not the public one); the cost of that in bias is not measured and may favour the public features. Not saved: how often a chosen penalty lay at the edge of the grid. Near-twins (5 pairs) not kept in one fold here. Useless columns cost .012 / .018, so codes of different length are not compared evenly.

**Where the public features' lead sits (FF - FV, gentler; split made after the results, 27 Dec, 23:40 GMT):** mostly T1 codes on cortical thickness, +.083 [.065, .096]; T1 on volumes, area, cortical volume +.018 to +.024; FLAIR codes +.007 to +.008, thickness +.019 [.008, .029]. FreeSurfer measures thickness on the same T1 scan, so scanner, scan quality and anatomy are not told apart. How well the public features tell the scanner is not saved anywhere.

## Triple check, 27 Dec 2026, 23:15 to 23:45 GMT (summary; details in the section above)

- **The verdict stands:** small regions cut to 512, against a second copy: +.0081 [.0037, .0119] with one scan, +.0087 [.0043, .0132] with both. No gain worth having.
- **Formulas:** the project's assistant reports that the fitting code agrees with a separately written slow version on made-up data (largest difference 3e-13; its scripts are in the project files under regions-bias-check; I have not run them). **Recount:** `check376.py`, from the saved group-level parts, gives the same main numbers.
- **Not said at first:** small regions at full length (2,048) against three big copies gain .0175 with one scan and .0155 with both, close to the .02 line. The codes differ in length.
- **Where the public features' gain sits:** thickness, T1 codes. Against a second copy: thickness .0490 [.0389, .0599] / .0697 [.0581, .0830]; the other three families .0143 [.0106, .0190] / .0216 [.0170, .0271]. Against ONE copy: all .0313 [.0265, .0362] / .0374 [.0316, .0436]; thickness .0552 / .0745; the other three .0222 / .0233.
- **Not measured:** 710 of the 982 fitting people trained our networks and, as far as can be checked, not the public one. That may favour the public features.
- **Follow-up job, suggested for after 22 January, NOT approved.** One CPU job on saved codes, about 4 to 5 hours, no training. Codes F, FF, FS, FV and the public features alone (V). (1) Usual fit with the scanner labels adjusted for, by family and without thickness: does FF - FV hold? (2) F + V against V alone: are our regions needed? (3) Fitted within the 272 new people, and on equally many old ones: do our codes lose more than V? In a small made-up test the gain shrinks to about a third there, so the .02 line can't be used, and only a large effect of memorisation could be excluded. (4) Near-twins in one fold, new folds, new studies, how often a penalty lies at the edge of its grid. It could not show that the gain is anatomy: scan quality has no label, and the 272 people are the same. Its rules would have to be written and frozen first.
- **Added to "Not measured":** V is not wholly free of the 710 either. The public network never saw them, as far as can be checked, but the cut of its features to 32 components a region was fitted on the 1,121 training people (`stage375/score375.py:78-79`). The plain patterns of stages 323, 371 and 380 were fitted on the same 1,121 too.
