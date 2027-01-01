# Stage 418, attempt D, second version of the rules: equal-spread patterns and the 253 real measures. Replaces RULES_D.md (frozen 21:02 GMT; nothing was sent or read under it).

Changed on the project coordinator's relay of 21:02 GMT: scans without drawn spots, with networks trained on them; own variation beside whole measures; one scan and both; patterns beside a network. Known when this was written: attempt A's result, stage 419's result. One processor job, nothing trained.

**People, measures, reader, bias.** Stage 384's: 982 people with FreeSurfer, five folds over all of them, scored on the 272 whom no network saw; its reader, its studies and its bias code, imported. Scans: `bank_n4_96` (2 mm, no drawn spots). Networks: whole brain, 2 mm, 512 numbers a scan, step 20,000, seeds 42, 1, 2: stage 333's contrastive and stage 344's autoencoder (stage 371's Se and Qe). They train on the scans as they are.

**Sets (numbers a scan).** All patterns are learned on the 1,121 training people, equal spread as in RULES.md.
- (a) 512 loudest patterns of the scans as drawn from the scanner ("as they are"); (b) 512 loudest at equal spread; (c) 512 numbers that predict the other scan at equal spread (AMENDMENT.md); (d) contrastive codes; (e) autoencoder codes.
- (d) beside (b), (d) beside (a), and (d) beside another seed of (d) (42 with 1, 1 with 2, 2 with 42): 1,024 numbers.
- Described: 1,024 patterns, as they are and at equal spread; (a) and (b) with every pattern scaled alike; every voxel scaled alike (the whole scan).
(a), (b), (c) and the 1,024 are used at natural size (turned by a fixed random rotation), because the reader scales every number and stage 323 found that scaling plain patterns alike costs bias.

**Questions.** Both scans side by side, usual adjustment, the 253 measures with the four families counting alike. Line .02; 1,000 resamples of the 272 people and of the three networks.
1. Does (b) leave less bias than (a)?
2. Does (b) leave less bias than (d)?
3. Does (d) beside (b) leave less bias than (d) beside (a)?
Words: LESS BIAS if the mean is .02 or more less and the interval is above 0; NO GAIN WORTH HAVING if the interval's upper end is below .02; CAN'T TELL otherwise; MORE BIAS if the interval lies below 0.

**Described.** The same with the gentler adjustment. Readings (R2) from T1, FLAIR and both of: the 253 whole measures; each one's own variation (left after the five main patterns of the measures, learned in training people), as families, stage 419's 192 and its faint third; the own size of the four ventricles and the six grey structures (stage 410: log size left after the other structures, head size, field strength and FreeSurfer version). On the scans with drawn spots, attempt A's reader: 1,024 patterns at equal spread, and the natural-size forms of 512 as they are, 512 and 1,024 at equal spread.

**Checks. A failed one stops the job.** People and order are stage 384's. The table's whole measures are stage 384's within 1e-9. (d) and (e) give stage 371's readings within 1e-4 and its gentler bias within 5e-4 over all 272 people, and the same studies within 1e-9. All numbers finite.

**What cannot be concluded.** Nothing here is a network trained on equal-spread scans. The simulated studies take their links from FreeSurfer measures, not from disease. One set of patterns, no error bar for learning them.
