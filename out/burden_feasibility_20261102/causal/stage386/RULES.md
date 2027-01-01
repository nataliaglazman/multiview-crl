# Stage 386: a smarter way to combine the 16 region codes. Does it give contrastive an edge over the 16 region autoencoders?

Written 28 Dec 2026, before this stage's code and before any score. The user, 28 Dec 2026 06:08 GMT: "What about an interesting way to combine the 16 parcels to find some edge over the 16 autoencoders?"
Saved codes only; nothing is trained.

## Rules, as given by the project's assistant (word for word)

- Ways of combining, all given to BOTH models, each with T1 and FLAIR codes averaged and side by side:
  W0 today's: all regions joined, one ridge penalty.
  W1 one ridge penalty per region (banded ridge; penalties chosen inside training folds).
  W2 one reader per region, then a non-negative combination of their out-of-fold predictions.
  W3 agreement weighting, no labels: within each region, find the directions where T1 and FLAIR agree (regularised CCA on training people), scale each by its agreement, then W0's ridge.
  W4 the same as W3 but across all 16 regions together.
  W5 one similarity (RBF) kernel per region, summed with the linear one, then kernel ridge.
- Choosing: 5-fold cross-validation over people inside the 710 only, mean R2 over the 253 measures. Each model gets its own best way. The 272 are scored once, after the choice is written down.
- Main question: best contrastive minus best autoencoder, both scans, on the 272, mean R2 with stage 371's weighting (four kinds of measure equally) and its bootstrap over people. "Edge" = gap at least .01, 95% interval above 0, and the gap above 0 for every contrastive copy. Otherwise "cannot tell" or "no edge that counts". Also report W0's gap, so that we see whether combining changed the gap, with an interval on that change.
- Second question, also about using the 16 regions together: WHERE. Run stage 361's group rule and the current rule (stage 320) on the autoencoder's region codes, exactly as was done for contrastive, on the 156 measures with a known place, with contrastive at the same resolution and the same people. Report right region found, completely wrong groups, and share of named regions that are right. "Edge" = at least 8 more measures right AND no more completely wrong groups, with a paired 95% interval from resampling people (or, if too slow, measures in left/right pairs; say which) above 0.
- One scan only: described, no verdict. By kind of measure: described.
- State the limits: one autoencoder copy, the 272 have been used by many stages, six ways tried.
- Check the code on made-up data with a known answer (shuffled codes read about 0; W0 reproduces stage 371's saved averages for both models to rounding; no person in two folds). If W0 does not reproduce them, stop and find out why before scoring anything else.

## Already seen when this was written

- **With today's reader the gap already looks like an "edge" by the rule above.** Stage 371 saved, both scans, all 253, kinds alike: contrastive .318, .316, .311 (its three copies), autoencoder .299. Seed 42 against seed 42: +.020 [+.010, +.032].
  That reader is a ridge followed by a kernel on what it leaves; W0 here is the ridge alone, not seen. So **"edge" can come out without the new ways doing anything. The answer to the user's question is the change in the gap, not the word "edge"**, and the report must say both.
- Bias (not tested here) showed no lead that counts with both scans, for whole-brain codes. A gap in reading is not a gap in bias.
- Stage 361 on contrastive region codes at 2 mm (three copies pooled): the group rule finds 123 of 156, stage 320's rule 105. Never run on an autoencoder.

## How I carry them out (mine, same time)

**Codes and people.** Contrastive: stage 330's F16, seeds 42, 1, 2. Autoencoder: stage 352's Ap, seed 42 (partner's step). 16 regions x 32 numbers a scan, 1 mm, the same 16 places in both and in stage 320's answer key (checked). 982 people with the 253 measures: 710 the networks were trained on, 272 not.

**Two inputs.** "Average": each scan's numbers scaled on the fitting people, then averaged. "Side": both scans' numbers next to each other (today's form). Six ways x two inputs = 12 candidates a model. In W1, W2 and W5 a region's T1 and FLAIR numbers stay together.

**The ways.** Numbers are scaled on the fitting people unless a way sets the scale. The penalty is chosen per measure by leaving one fitting person out, on stage 260's 17 values. Every similarity matrix is brought to W0's total size, so the 17 values mean the same.
- W1: 249 sets of region weights, the same for every measure and model: all equal (this is W0); one region 2, 5 or 20 times the others (48); 200 random sets (Dirichlet, half at 0.3, half at 1). Each measure takes the set and penalty with the lowest leave-one-out error.
- W2: five inner folds of the fitting people give each region's out-of-fold prediction; non-negative least squares without a sum constraint.
- W3, W4: both scans' covariances get a ridge of (.01, .1, .3, 1 or 3) x their mean variance. The value and each direction's agreement (the correlation of the pair in people left out, five inner folds, averaged by rank, below 0 set to 0) come from the fitting people without labels. After this the numbers are **not** scaled again, or the weighting would be undone.
- W5: width .0625, .125, .25, .5 or 1 (as a multiple of 1 / the median squared distance in the region); share of the RBF part .1, .3, .6 or .9.

**Choosing.** Out-of-fold predictions over the 710, five folds (seed 386), R2 per measure, the four kinds alike. Contrastive's score is the mean of its three copies, so all copies get one way. The choice and its checksum are written to a file before any of the 272 is scored by a new way. (The brief says "mean R2 over the 253"; I use the four kinds alike here too, as in the main question. The plain mean is shown and, if it would choose otherwise, that is said.)

**Scoring the 272.** Stage 371's own folds: five over all 982, scored on the 272. So a person among the 272 is read by a reader fitted on 710 and 272 people alike, never on themselves. Beside it, described: the reader fitted on the 710 alone.

**W0 repeats stage 371.** Stage 371 saved only its curved reader. So the gate is that this reader, run on the same columns, gives the saved averages (four codes, one scan and both, all 253 and each kind) within 1e-5. The same call gives its straight line, and my W0 (side) must equal that within 1e-6 per measure. The curved reader's gap is shown beside W0's. (Stage 383 did the same.)

**Interval.** Stage 371's 1,000 draws of the 272 people (seed 181), the same for both models; the contrastive R2 is the mean of its three copies in each draw. Beside it, described: the copies drawn again too.

**Words, main question.** EDGE as in the rules. NO EDGE THAT COUNTS: the interval's upper end is below .01. CANNOT TELL: anything else.
**The change:** (best minus best) minus (W0 minus W0), same draws. "Combining widened the gap" only if its interval lies above 0; "narrowed" if below 0; else "no clear change". Also shown: what the chosen way adds to each model.

**WHERE.** T1 codes, 10 components a region, 701 people, age, sex and APOE4 adjusted for, groups of at most 4 regions, answer key and rules of stages 320 and 361, their own code.
- One autoencoder copy may only be compared with one contrastive copy, because three pooled copies have an advantage. So each contrastive copy is run alone; the contrastive number is the mean of its three single-copy runs. The three pooled are shown, no verdict.
- **The verdict rests on the group rule, plain version** (stage 361's best). Its sensitive version and stage 320's rule are shown with their own words, and are not the verdict.
- "Completely wrong groups": small groups with only wrong regions, as a count.
- Interval: **measures are resampled, in left/right pairs, not people.** Drawing people with replacement repeats people, and both rules rest on p-values that repeats make far too small. So the interval does not hold the luck of which people were scanned.
- EDGE: at least 8 more right, no more completely wrong groups, interval above 0. NO EDGE THAT COUNTS: upper end below 8. CANNOT TELL: else.
- FLAIR: shown, no verdict.

**Gates; if one fails, nothing after it is scored.** G1 the code files' checksums. G2 the repeat of stage 371. G3 nobody in two folds, and nobody of the 272 in the choosing. G4 shuffled people: every way reads at most .02 in the choosing folds. G5 stage 361's saved groups (2 mm, three copies, plain and sensitive) come out exactly again.

**Recount.** A second program with its own readers (scikit-learn; scaled numbers, not similarity matrices) computes W0 and the chosen ways on the 272 again: every mean R2 and gap within .002, same words.

**Expectation (before any score).** Contrastive chooses W1, W3 or W5, the autoencoder W1 or W5. The word is EDGE (60%), mostly because W0's gap is already near .02. The change: no clear change (75%), widened (15%). WHERE: cannot tell (55%), no edge that counts (30%).

## Limits, named beforehand

- One autoencoder copy, so the interval leaves out its training luck; contrastive copies of one arm lay up to .007 apart here.
- The 272 have been used by many stages. Six ways, two inputs were tried; the choosing is inside the 710, but **the networks were trained on those 710**, so the way that wins there need not win on new people.
- Five near-twin pairs are among the 982 and may fall into different folds; stage 371 found that this moves its gap by less than .001.
- The readers are not fitted again in each draw.
- Many of the 253 measures overlap.
