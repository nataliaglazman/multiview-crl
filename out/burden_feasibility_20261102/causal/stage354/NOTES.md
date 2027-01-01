# Stage 354: how much of the run-to-run stability comes from what only one scan type shows?

**Status:** rules written 26 Dec 2026, 18:45 GMT, before this stage's code and before any of its results. The user, 26 Dec 18:40 GMT: "But isn't some of that seed
stability related to the scan type? Can we control for that?" Follows stage 348. No network is trained, no GPU job, no commits, no pushes. One CPU job (`burden-s354-score`).

## Question

Once content found in only one scan type is taken out, how stable is each model from one training run to the next? And how much of the plain stability is that content?

## Known before these rules (not blind)

- **All of stage 348.** Components 1-20, contrastive / autoencoder. Same scan, another run: 2 mm .971 / .975, 1 mm .969 / .974. The other scan, the same run: .936 / .662 and
  .942 / .673; the other scan, another run: .922 / .662 and .926 / .675. New people, other scan, another run: .785 / .610 and .806 / .630; the same run .790 / .612 (2 mm).
  So the ratio ruled here is roughly known: about .985 / 1.00 on all people, .99 / 1.00 on new ones.
- **Stage 184, synthetic.** True content predicts .88 / .49 of the 10-unit codes and true style -.02 / .15; at 16 units .80 / .32 and -.02 / .10.
- **Stage 125.** ADNI codes carry the scanner and protocol, which both scans of a visit share.
- **Not known:** anything weighted by variance over these components; the left-over part; canonical directions; anything with acquisition removed; what either part says about the
  brain measures; what the parts hold on synthetic codes.

## Codes

Stage 348's files, step 20,000, 512 units: Se / Qe (2 mm contrastive / autoencoder), R1e / P1e (1 mm), runs 42, 1, 2; R6 / P6, the 1 mm pair with six runs; U2, U1, untrained.
1,121 people trained on, 431 new.

## The split, for run j and scan type v (u is the other type)

- **Y**: run j's top 20 components in v (fitted on the training people), in their own sizes.
- **S, the shared part**: Y as predicted from run j's own u code (K' readout), never by a readout that saw that person. **R, the left-over part**: Y - S.
- S is what the other scan *predicts*, so it is a little smaller than what the two scans share: each scan says the shared content with some noise of its own. R then
  holds scan-specific content **and** shared content the other scan states badly. R's share is an upper limit for "scan-specific".

## Three ways to read

- **New (the main one):** every readout is fitted on the training people and scored on the 431 new ones. S for a training person comes from five folds; for a new person from the
  readout fitted on all training people.
- **Inside new:** the same, five folds within the 431 new people. The contrastive T1-FLAIR match is partly memorised on training people, which can mistune a readout.
- **All:** five folds over all 1,552 (stage 348's folds).

## Measures

"By variance": 1 - (squared error) / (variance), summed over the 20 components in their own sizes. "Every direction": stage 184's a, each direction counted once. K' unless said.

1. **Shared part.** Run i's v code predicts S of run j (raw), and run j's own v code does (the ceiling). **Ratio = raw / ceiling**, each averaged over the two scan types first.
   By variance is the main score, every direction beside it.
2. **Left-over part.** The same for R, with its own ceiling and ratio, and R's share of Y's variance.
   **The split of the plain agreement:** cov(prediction of Y, Y) = cov(prediction, S) + cov(prediction, R), summed over components, divided by Y's variance. The left-over share is
   the second piece over the sum. Beside it, the plain agreement by variance, and the **equal-noise estimate** of what the scans share: the square root of the share of each
   direction the other scan predicts, weighted by variance. It is right if both scans state shared content equally well.
3. **Canonical directions** between run j's top 20 components in v and its top 50 in u, fitted on training people, most shared first. In groups of five: how far the two scans still
   agree on them in the people read (squared correlation), and how well run i's v code predicts them.
4. Every number is given for the three ways to read.
5. **Acquisition removed.** Before anything else, each code unit loses what a ridge fit on the acquisition settings predicts (fitted on training people; training people by five
   folds). Then the plain agreement and measures 1 and 2 again. Two versions: **labels** (site, T1 and FLAIR protocol, ADNI4 protocol, phase, field strength: stage 106's and
   255's) and **labels and image statistics** (also stage 125's noise, spread and skewness of both scans, from the 2 mm bank). Spread and skewness can hold anatomy, so the second
   version may take out too much. People with no label go into each label's "other" column.
6. **Synthetic, on this PC.** Stage 184's codes with 10 units (ten runs a model) and 16 (five), all components, five folds over 1,000 people.
   (a) True content (7 factors) and the scan's own true style (gain, bias, noise) each predict S and R (by variance). (b) Agreement after taking out what a K' readout of the scan's own
   true style predicts from each code, against the plain one. (c) Measures 1 and 2.
   **(a) passes for a model** if, as medians over runs, content predicts at least .80 of S, own style at most .10 of S, and, where own style predicts at least .05 of Y,
   own style predicts more of R than content does. If the model's Y holds less style than that, R is not judged. If (a) fails, the split does not do its job.
7. **What the parts say about the brain.** Stage 344's 84 measures, reader, folds and 272 new people: R2 from Y, S, R, and S and R together, one scan at a time. Scan-specific
   content may be real anatomy (lesions on FLAIR), so it is not called style.

## Rule

**Main statistic:** measure 1's ratio, by variance, on new people, median over pairs, contrastive minus autoencoder, at 2 mm and at 1 mm. Stage 348's words:

- **Clear difference:** the gap is at least .03, its 95% interval (1,000 resamples of new people) is on one side of 0, and the ranges over pairs do not overlap.
- **No difference that counts:** the gap is below .03 and the whole interval is inside +/-.03.
- **Cannot tell:** anything else.
- **Not read** if the median ceiling is below .2 for either model.

Everything else is described. Three runs is few and pairs of runs are not independent. The interval covers other people, not other runs.

## Checks. If one of 1 to 4 fails, nothing is ruled

1. The files are stage 348's (checksums; for the six-run and untrained codes, those its log printed).
2. On all people, every direction, this code repeats stage 348's saved numbers (within 1e-6): same scan another run, and the other scan the same run, for every kind.
3. People shuffled (the target run's people, within training and within new separately), Se and Qe: raw measure 1 by variance on new people is **not above +.03**. Values below 0 cannot make
   agreement; they are reported. (Stage 348's two-sided bound failed by .004 on that side.)
4. A second program counts the main numbers again from the saved group tables.
5. The trial, before the real run: made-up codes with known shared, scan-specific and run-specific parts return what was put in, also when the T1-FLAIR match holds in
   training people only.

## Expected

- 2 mm and 1 mm: ratio .96 to 1.00 for both; "no difference that counts" 75%, "cannot tell" 20%.
- Left-over share of the plain agreement on new people: contrastive .15 to .25, autoencoder .35 to .50. On synthetic: contrastive under .1, autoencoder .2 to .5.
- Labels removed: every number falls a little, the ratio hardly.
- Brain measures: S reads nearly as well as Y for the contrastive code; for the autoencoder R adds clearly.

## Changes to the brief, made before any result

- **The split of the plain agreement uses covariances.** Explained variances of S and R do not add up to that of Y: S carries the other scan's noise, R the same noise with
  the other sign, and the cross term can be as large as the pieces. The covariance split adds up exactly.
- **R gets a ceiling and a ratio too.** For the same reason even two identical runs predict R only partly.
- **The equal-noise estimate** is added, because R's share overstates what is scan-specific.
- New people: one readout fitted on all training people, not the mean of stage 348's five, so the new-people values differ slightly from its.
- `HANDOFF.md`'s next free number still reads 354; this thread may not edit it.
- **From the trial on made-up codes (19:10, before any result on real ones).** Every measure returns what was put in; the ratio is exact where runs differ in nothing of
  their own and reads up to .04 low where they do (.54 for .58, a fifth scan-specific and a fifth run-specific). Read inside the 431 new people only, raw values and ceilings are both up to .11 low (345
  people to fit on); the ratio moves by .06 at most. So the raw values of the two ways are not comparable, the ratios are. No rule changed.

## Result (26 December 2026; job done 19:42 GMT, written 19:44)

**All checks pass.** Stage 348 repeated within 1e-12; people shuffled -.093 / -.102 (not above +.03); the second program agrees on 2,889 numbers; the trial and a rehearsal of the whole job passed.
Nothing is missing. Job `burden-s354-score`, submitted once, 19:32 GMT.

**Rule, new people, contrastive against autoencoder:** 2 mm .996 (.995 to .998) against .998 (.996 to 1.002), gap -.002 [-.004, -.000]; 1 mm .994 (.991 to .995) against .999 (.997 to .999),
gap -.005 [-.007, -.003]. **No difference that counts, twice.** The same words in every other way of reading.
**The ratio hardly separates anything:** untrained networks reach .94 (2 mm and 1 mm). The split below says more.

**Described** (new people / inside new people, medians):

- **Left-over share of the plain agreement:** contrastive .080 / .181 at 2 mm, .070 / .165 at 1 mm; autoencoder .250 / .308 and .247 / .315. Scan-specific if both scans are equally noisy:
  .099 / .108 and .087 / .097 against .183 / .223 and .178 / .223. Untrained .32 to .34 on new people.
- **Left-over part from another run:** contrastive .006, and its own scan reads it no better (.024): nothing repeatable there. Autoencoder .440 of a possible .486 (ratio .91).
- **Canonical directions 16 to 20, 2 mm:** the two scans agree .27 in the autoencoder and .73 in the contrastive code, yet two runs agree .954 and .949. So the autoencoder's runs repeat what one scan type
  shows as faithfully as what both show.
- **Acquisition removed:** the labels predict .016 / .033 of the 2 mm code variance (.05 / .09 with image statistics). No plain agreement on new people moves by more than .006 at three runs, and the ratios stay.
  The fit is linear; field strength had one class.
- **Brain measures (84, 272 new people), 2 mm, from 20 components:** contrastive Y .209, S .211, R -.009; autoencoder Y .267, S .271, R .019. Lesion volume (ST128SV) on FLAIR is the exception: the
  autoencoder's R reads .124 and S and R together .334 against S .189. (The whole 512-unit codes order the other way round, .41 against .34 in stage 348.)
- **Synthetic, (a) passes for both models and widths.** Autoencoder, 10 units: true content predicts .956 of S and .007 of R, own style -.013 of S and .695 of R. The contrastive code holds no style, so its R
  is not judged. Left-over share .013 / .266 (10 units), .032 / .279 (16). With true style removed, every direction: contrastive .934 to .914 and .907 to .892, autoencoder .846 to .689 and
  .768 to .608. Part of any fall is noise the removal itself adds.

**Expected and found.** Hit: the ratios, the rule's word, the synthetic shares, labels hardly matter, S reads as well as Y. Missed: the left-over shares on new people are smaller than expected
(.08 for .15 to .25; .25 for .35 to .50). Partly: the autoencoder's R adds to S on brain measures, but little (.293 for .271), except for lesions.

**Limits.** Three runs, pairs not independent. The left-over share is an upper limit for "scan-specific". By variance, the strong directions dominate. Only the top 20 components are split.

## Looked at again (26 December 2026, 19:57 GMT; after the result)

The user, 19:49 GMT: "okay evaluate this again. does the way you ran the analysis make sense". Partly. The numbers stand; two readings do not. `recheck354.py` (made-up codes only) tests two of the points.

1. **The ruled ratio could hardly have come out otherwise.** Dividing by the run's own T1 code cancels scan-specific content, and the plain agreement was already known to be about .97. Made-up runs
   that agree .97 give a ratio of .966 or .947 (scan-specific .1 or .4), and identical ones 1.000 whatever is scan-specific. Untrained networks read .94. "No difference that counts" is correct and nearly empty.
2. **Withdrawn: "at most 8%" for the contrastive code** (Result, first described item, "new" values). With a match memorised in training, readouts fitted on training people understate the left-over share by about half (.104 for
   .191, and .207 for .361, on made-up codes); fitted inside the new people they do not (.206, .383). The fair pair is **.181 against .308** (2 mm; .165 against .315 at 1 mm), as upper limits, or **about .10 against .18 to
   .22** by the equal-noise estimate, which the memorised match hardly moves.
3. **The direct control was already in stage 348:** run i's T1 code predicts run j's FLAIR code, new people, every direction: 2 mm .785 against .610, 1 mm .806 against .630, untrained .31 and .22. The ratio
   divided this difference away. Those readouts are fitted on training people.
4. **"Only one scan type" is not separated from "only this one scan".** Both runs see the same image, so noise, movement and artefacts of that image repeat too. A second T1 of the same person would separate them.
5. **"Shared" is not "anatomy".** Position, brain mask and scanner are common to both scans. The labels' removal was linear.
6. **Each model is marked on its own top 20 directions,** about half of its code's variance, so the two are not asked about the same content. Contrastive training also rewards a T1-FLAIR match directly.
7. Three runs; the intervals cover people only.

**Unit by unit** (`units354.py`, 26 December 2026, described; the user: "i thought that in general autoencoder cross seed stability isn't that high though?"). On the synthetic codes the best one-to-one match of
units between two autoencoder runs is .762 (10 units) and .767 (16), against .780 and .782 for one code randomly turned: no better than chance. Contrastive .768 and .593 against .791 and .677. So
stages 348 and 354 measure whether runs hold the same information, not whether their units match. Not measured on ADNI.
