# Stage 304: on real scans, how much bias is left after adjusting for a learned code?

First rules: 22 December 2026, 01:38 GMT. **Rewritten at 02:22 GMT the same day**, after the two quick checks below showed how
well each code reads lesion load, and before any bias was estimated with these codes. Desktop session 43e31927. The user:
"yes, rewrite the rules". The first version is kept whole in `prior/rules_v1.md`. **Nothing runs until the user has checked
these rules and approved the cluster job.** No training. This is experiment 7 of the MVP paper draft.

## Question

Take real ADNI scans and let one real brain measure, such as white-matter lesion load, drive a simulated treatment and a
simulated outcome. That measure is then the only confounder, and the true effect is 1. Now adjust for a code learned from
the scans instead of for the measure.

1. How much bias is left, with either code?
2. Does the **cost rule** give the size? It says: bias left = price × unread share. The **price** is the bias when nothing is
   adjusted for. The **unread share** is 1 − R² of the measure read from the code.

The rule can fail here. The adjustment never sees the measure, only the treatment and the outcome, so it may miss content
that the code holds.

## Why the question changed

The first version asked which code leaves more bias. With one scan the contrastive code reads lesion load much better (.544
against .381). With both scans there is no clear difference (.645 against .585, quick check Q), nor at 256 or 128 units
(quick check W). The gap in bias should then be about .04, and this test cannot see a gap under about .08. What either code
leaves behind is far larger: the rule predicts .23 and .27, from a price of about .65.

## Design

- **Codes:** the contrastive code (stage 281's R_stop) and the autoencoder code (ae512), 512 units per scan, seeds 42, 1 and
  2. The T1 and FLAIR codes are put side by side.
- **People:** stage 281's 982 with FreeSurfer measures. 710 were trained on and 272 held out. Every result is computed on the
  272.
- **Measures:** lesion load (FreeSurfer's ST128SV) for question 1. For question 2, the 84 of FreeSurfer's 253 measures that
  the two codes read best, lesion load among them (list fixed in `prior/measures.json`). The others are left out because
  there the rule holds by itself: little is read, so nearly all of the bias stays. Each measure is prepared as in stage 281
  and scaled to mean 0 and SD 1.
- **Studies:** 100 simulated studies per measure M, the same for every code. Treatment is given with probability .1 + .8 ×
  logistic(M). Outcome = M + treatment + random noise (SD 1).
- **Estimator:** stage 281's reader predicts treatment and outcome from the code, in five folds over the 982, so no one is
  predicted by a reader that saw them. The effect is the slope of what is left of the outcome on what is left of the
  treatment, in the 272. **Bias** is the mean estimate minus 1.
- **What is reported:** the median of three seeds, with 95% intervals from 1,000 resamples of the 272 people, the same for
  every code.

## Rules

Each model gets its own word.

- **R1, bias left (lesion load).** "Clear bias is left" if the whole interval lies above .10, a tenth of the true effect.
  "Little bias is left" if it lies below .10. Otherwise "unclear".
- **R2, the cost rule (84 measures).** A measure's **miss** is the distance between the bias left and price × unread share,
  within one code. "The rule gives the size" if the average miss has its whole interval at or below .05. "It does not" if the
  whole interval lies above .05. Otherwise "unclear".
- **R3, one scan (second question, kept from the first version).** On lesion load, with the T1 or the FLAIR code alone and the
  two results averaged: "the autoencoder costs more" if it leaves at least .06 more bias (first .03; raised on 22 December at
  03:02 GMT, before any result, see "Gates 1 and 4 before the job"), the interval of the difference lies
  above 0, and all nine pairs of seeds agree. "The contrastive code costs more" is the mirror image. Otherwise "no clear
  difference".

**Always reported beside R2, no verdict:** bias minus the rule for lesion load and for the right lateral ventricle, the best
read of the familiar measures. The average can pass while the rule is too low for the best-read measures (see the sizing).

**Described only:** the difference between the two models with both scans, the scan's 64 main patterns, UC Davis lesion
volume, and lesion load with the 256- and 128-unit codes.

| Result | What the paper may say |
|---|---|
| R1 clear and R2 passes, both models | On real scans, adjusting for a learned code leaves clear bias when lesion load is the confounder, and the unread share predicts how much. |
| R1 clear, R2 not passed | Bias is left, but the unread share does not give its size on real scans. |
| R1 not clear | Section 4.4 reports how well the codes read, and makes no causal claim. |
| The two models get different words | Both are reported. No claim about which model is better. |
| R3: the autoencoder costs more | True when only one scan is used. |

## Predictions, fixed now

- **R1:** clear bias is left with both models (confidence high). The rule gives .23 for the contrastive code and .27 for the
  autoencoder. The bias itself should come out .01 to .06 higher, because the adjustment sees only the treatment and the
  outcome.
- **R2:** the rule gives the size for both models, with an average miss of about .02 (confidence fairly high). For the
  ventricle the rule gives about .12, and the bias should come out .05 to .09 higher.
- **R3:** the autoencoder costs more, .42 against .31 (confidence fairly high).

## Can the test see it? (made-up data only, `prior/`)

`sizing_real.py`: made-up codes with stage 281's people and width, the project's own reader, and 84 measures read about as
well as the real ones (median R² .31, real .34).

| Made-up data | R1, lesion load | R2 |
|---|---|---|
| Like the real reads (7 data sets) | clear in 7; bias .29, interval ±.07 | passes in 7; average miss .018 |
| The measures sit in faint directions of the code (14) | clear in 14; bias .35 and .41 | passes in 14; average miss .019 and .032 |
| A wrong rule: the bias follows the square root or the square of the unread share, or is the same for every measure (7 each) | | "it does not" in 21 of 21 |

- R1 does not fire by itself: a measure read almost fully (unread share under .12, `sizing.py`) got "clear bias" in 1 of 14
  cases.
- **What R2 cannot see.** With the measures in faint directions R2 still passed, while the bias was above the rule by .03 to
  .06 for lesion load and by .05 to .09 for the ventricle. That is why those two are always reported.
- R3's sizing is the first version's: the expected gap was found in 47 of 48 data sets, and in 0 of 24 with no gap.
- A first try with a simpler stand-in reader was thrown away, because it read the measures worse than guessing.

## Gates (any failure stops the stage)

1. The six code files are stage 281's, by checksum, at steps 8,000 / 16,000 / 8,000 for the contrastive code.
2. The reads match what is on file within .002: both scans against quick check Q, one scan against stage 281.
3. For lesion load, and on average over the 84 measures, adjusting for the true measure leaves a bias within ±.03, and
   adjusting for nothing leaves .3 or more.
4. Before the job, its own code is run on made-up data and must repeat the table above. R3 must fire in at most 2 of 40 data
   sets with no gap and in at least 32 of 40 with the expected gap. If not, the margins change here first, with the date.
5. **Privacy:** group results only (bias, reads, intervals). No names, subject IDs or per-person values leave the cluster.

### Gates 1 and 4 before the job (22 December, 03:15 GMT; no result of the bias test on ADNI exists yet)

- **Approval.** The user said "yes" to: "run two CPU jobs on the cluster with no training: the ADNI bias test, and a lesion reading
  from the 1 mm models and the pair of models that differ only in their loss".
- **Gate 1 cannot be checked as written:** stage 281 recorded no checksums. In its place: the six files date from 10 and 19
  December, before stage 281's result of 20 December; the job checks the checksums taken today; and gate 2 must repeat stage
  281's own reads.
- **Gate 4, the table above: passes.** The job's own code repeats every count (clear in 7 of 7 and 14 of 14; R2 passes in 7 of 7
  and 14 of 14; the wrong rules get "it does not" in 21 of 21) and the average misses (.018, .019, .032). The lesion bias comes
  out at .32, .35 and .38, within .03 of the table, because the simulated studies are new draws.
- **Gate 4, R3: it failed at .03, so the margin changed.** R3 found the expected gap in 40 of 40 data sets, but it also fired in 4
  of 40 with no gap (the limit is 2). **The margin goes from .03 to .06.** On the same data that gives 40 of 40 and 0 of 40. Forty
  fresh data sets with no gap, made after the change, give 0 of 40 (largest difference .054).
- **UC Davis volume (described only):** the correction for scanner settings is fitted once over everyone, not inside each fold as
  in quick check Q. Q's own read is still repeated for the gate.
- Code: `quick/bias304.py` cc98d4b877ca (its 10 tests pass), `quick/check304.py`, `quick/job_b304.sh` 4ec9af4ccc99.

## Result of the bias test (job burden-s304b, 22 December, 03:16 to 03:23 GMT; written 03:24)

**The gates pass.** The reads repeat quick checks Q and W and stage 281 exactly. Adjusting for the true measure leaves .004 for
lesion load and -.004 on average over the 84 measures. Adjusting for nothing leaves .63 for both.

| Rule | Contrastive | Autoencoder | Word |
|---|---|---|---|
| R1: bias left, lesion load, both scans | .277 [.223, .332] | .304 [.245, .361] | **clear bias is left**, both models |
| R2: average miss of the cost rule, 84 measures | .020 [.020, .032] | .021 [.018, .031] | **the rule gives the size**, both models |
| R3: bias left, lesion load, one scan | .290 [.235, .349] | .405 [.341, .474] | **the autoencoder costs more**, +.114 [+.081, +.150], seed pairs +.101 to +.132 |

**Reported beside R2, as fixed before.** The bias left is higher than the rule says for lesion load, by .050 [.001, .095]
(contrastive; rule .223) and .059 [.015, .092] (autoencoder; rule .261). For the right lateral ventricle it is .144 (rule .126) and
.147 (rule .121).

**Described, no rule.**
- With both scans the two models do not clearly differ: +.027 [-.004, +.057]. The contrastive code gains almost nothing from the
  second scan (.290 to .277), the autoencoder a lot (.405 to .304).
- The scan's 64 main patterns, which need no training, leave as much bias as either code with both scans (.278) and as much as the
  autoencoder with one (.419).
- UC Davis lesion volume: .342 and .354, both "clear bias is left" by R1's line. Codes of 256 units: .305 and .309. Of 128: .309
  and .312.

**Against the predictions.** R1 and R2 as predicted. The rule gave .22 and .26 (predicted .23 and .27), and the bias came out .05 and
.06 higher (predicted .01 to .06). R3 .40 against .29 (predicted .42 against .31). The ventricle came out only .02 to .03 above the
rule (predicted .05 to .09).

**What the paper may say** (the table under Rules, "R1 clear and R2 passes, both models"): on real scans, adjusting for a learned code
leaves clear bias when lesion load is the confounder, and the unread share predicts how much. R3's sentence is true only when one
scan is used. The treatment and outcome are simulated.

Files: `quick/out_bias/` (result.json 687876a8544f, rule.txt 0cfa2eedbc38; group results only).

## Quick check Q: does the lesion lead hold with both scans? (added 22 December at 01:43 GMT, before its code or result)

The user: "wait can we just run a quick test of this on both scans for now? the contrastive code's lesion lead (.54 against
.38) comes from reading one scan at a time." This is only the reading, not the treatment-effect test above. It runs as one
small CPU job on the cluster, which that request covers. The job of the full stage still needs its own OK.

- **What is read:** lesion load from each model's T1 and FLAIR codes side by side (1,024 units). People, folds, reader and
  resamples are stage 281's, unchanged. R² on the held-out people, the median of three seeds.
- **Rule, on FreeSurfer's lesion load** (stage 281's margin). Δ = contrastive R² − autoencoder R², both scans.
  - "The lead holds": Δ is .05 or more and its 95% interval lies above 0.
  - "The lead reverses": Δ is −.05 or less and its interval lies below 0.
  - "No clear difference": anything else.
- **Second measure, same words:** UC Davis lesion volume (376 held-out people). The older 20-unit codes reversed on it.
- **Described, no verdict:** lesion load's own part, the mean over FreeSurfer's readable measures (whole and own parts), the
  scan's 64 main patterns per scan, and what each model gains from the second scan.
- **Gate:** the one-scan reads of every measure match stage 281's within .002, or nothing is read.
- **Known before this rule** (stage 281's file, T1 / FLAIR alone): FreeSurfer lesion load .46 / .63 contrastive, .26 / .50
  autoencoder. UC Davis .31 / .48 and .16 / .40.
- **Expected:** the lead holds, at about .10 (confidence fairly high). The mean lead over all measures (.285 against .247
  with one scan) shrinks, because the autoencoder's two codes add to each other more.

### Result of quick check Q (job burden-s304q, 22 December, 01:51 to 01:54 GMT; written 01:58)

The gate passed: the one-scan reads match stage 281's exactly. R² on held-out people, median of three seeds:

| | Contrastive | Autoencoder | Δ [95% interval] | Scan's 64 main patterns |
|---|---|---|---|---|
| **Lesion load, both scans** | .645 | .585 | +.060 [−.017, +.126] | .629 |
| Lesion load, one scan | .544 | .381 | +.162 [+.107, +.224] | .372 |
| **UC Davis volume, both scans** | .488 | .449 | +.039 [−.023, +.087] | .510 |
| UC Davis volume, one scan | .393 | .279 | +.115 [+.075, +.155] | .273 |
| Mean of 192 measures, both scans | .273 | .283 | −.011 [−.026, +.003] | .229 |
| Mean of 192 measures, one scan | .285 | .247 | +.038 [+.019, +.057] | .195 |

- **The rule reads "no clear difference"** on both lesion measures. My expectation was wrong: I said the lead would hold at
  about .10.
- **The lead clearly shrinks:** by .102 [.051, .182] on lesion load, .076 [.028, .137] on UC Davis volume and .049
  [.038, .059] on the mean.
- **The autoencoder gains more from the second scan.** Joining the codes beats the average of the two single reads by .204
  [.141, .266] for the autoencoder and .101 [.043, .132] for the contrastive code (lesion load).

Looked at after the result, so not a test:

- One scan's contrastive code reads the average measure as well as the autoencoder's two codes together (.285 against .283,
  difference +.001 [−.018, +.020]).
- **The joined reading is not ideal for the contrastive code.** It reads the average measure best from T1 alone (.295), and
  joining FLAIR lowers that by .022 [.012, .030]. With each model at its best of T1, FLAIR and both, the contrastive code
  leads the mean by .017 [.001, .037]. On both lesion measures joining is the best way for both models, so the rule's answer
  does not depend on this.
- **Faint measures still go unread in both models.** What the 64 main patterns read of a measure still predicts what each
  model reads (rank correlation .92 and .95 over 506 FreeSurfer measures). The bar is no longer lower for the contrastive
  code: it reads half of the measures from .087, the autoencoder from .073 (one scan: .066 and .075).

**For the first version of the rules** (`prior/rules_v1.md`)**:** with both scans the cost rule now predicts a leftover bias of about .23 and
.27, so D is about .04. That is below what the test can see (about .08), so R2 will most likely read "no clear difference".

Files: `quick/` holds the reader, its tests and the job, `quick/out/` the results and logs, `quick/after/` the later looks. The
resamples stay on the cluster in `adni/stage304/quick/parts/`.

## Quick check W: the same comparison at 256 and 128 units (added 22 December at 02:05 GMT, before its code or result)

The user: "also can we run this comparison on the 256 and 128-wide codes". One more small CPU job, reads only, which that
request covers. Nothing is trained.

- **Codes:** stage 288's, trained at 256 and at 128 units per scan, three seeds each. The contrastive codes are taken at
  stage 288's stopping points (256 units: 6,000 / 8,000 / 8,000 steps for seeds 42 / 1 / 2; 128 units: 12,000 / 18,000 /
  12,000). The autoencoders have the same widths.
- **What is read, and how:** exactly as in quick check Q.
- **Rule:** Q's words, at each width on its own, on FreeSurfer's lesion load with both scans. UC Davis lesion volume is
  again the second measure.
  - "Width does not change the answer" if both widths get 512's word, "no clear difference".
  - If one width differs, it is named, and called weak evidence, because two widths give two chances.
- **Described, no verdict:** the one-scan reads, the mean over FreeSurfer's readable measures, each model at its best of T1,
  FLAIR and both (Q found that reading the codes side by side does not suit the contrastive code), and each width against
  512 units.
- **Gate:** every file records stage 288's stopping step and width. With stage 288's reader settings, the one-scan means over
  the 192 and 37 readable measures match stage 288's within .002, or nothing is read.
- **Known before this rule:** Q's result at 512 units. Stage 288's one-scan means, where the contrastive code reads more at
  both widths (+.046 at 256 units, +.038 at 128). Lesion load has not been read at these widths.
- **Expected:** "no clear difference" at both widths, with the contrastive code ahead by .03 to .08 on lesion load, and the
  mean about even (confidence moderate). Narrower codes make the side-by-side reading easier, so the contrastive code may
  do slightly better here than at 512.

### Result of quick check W (job burden-s304w, 22 December, 02:07 to 02:11 GMT; written 02:22)

The gate passed: the one-scan means match stage 288's exactly. R² on held-out people, contrastive / autoencoder, median of
three seeds, with Δ and its 95% interval:

| | 512 units (check Q) | 256 units | 128 units |
|---|---|---|---|
| **Lesion load, both scans** | .645 / .585, +.060 [−.017, +.126] | .574 / .583, −.009 [−.077, +.061] | .542 / .577, −.036 [−.102, +.050] |
| **UC Davis volume, both scans** | .488 / .449, +.039 [−.023, +.087] | .481 / .468, +.013 [−.045, +.067] | .431 / .466, −.036 [−.085, +.029] |
| Mean of 192 measures, both scans | .273 / .283, −.011 [−.026, +.003] | .272 / .269, +.003 [−.017, +.020] | .274 / .268, +.005 [−.008, +.019] |
| Lesion load, one scan | .544 / .381, +.162 [+.107, +.224] | .495 / .361, +.134 [+.079, +.200] | .504 / .366, +.137 [+.077, +.200] |

- **The rule reads "width does not change the answer":** "no clear difference" at every width, on both lesion measures. With
  one scan the contrastive code leads at every width.
- My expectation had the right word and the wrong size: I expected the contrastive code to be ahead by .03 to .08.
- **Against 512 units,** the narrower contrastive codes read lesion load less well, by .071 [.028, .112] at 256 units and .103
  [.036, .146] at 128. The autoencoder's do not (.002 [−.042, .066] and .008 [−.042, .059]). UC Davis volume falls clearly only
  at 128 units (.057 [.011, .096]; at 256 units .006 [−.029, .055]).

Looked at after the result, so not a test (`quick/after/look_w.txt`, `look_w2.txt`):

- Of the 192 readable measures, lesion load falls the most at both widths, in all nine pairs of seeds. The changes of the 192
  measures spread by only .015 and .020 (SD), and their mean does not move (−.000 and +.001). An average score would miss this
  loss.
- In the autoencoder the loss is small and spread out: the mean falls by .014 and .015, and 53 and 57 of the 192 measures fall
  in all nine pairs of seeds.
- **This is not the paper's "faint factors are lost".** Lesion load is the 3rd most visible of the 192 measures (what the
  scan's 64 main patterns read of it, .629). Visibility does not say which measures get worse (rank correlation +.23 at 256
  units and −.19 at 128).
- **Cautions.** It is one measure. Both falls are measured from the same three 512-unit codes, so they are not two separate
  findings. The second lesion measure agrees only at 128 units. The widths also stopped training at different steps. A fair
  test would write the rule first and read lesion load at 64 units and below, with the 128-unit codes as the start. Stage
  288 included it in its averages there, but no one has looked at it by itself.

Files: `quick/widths304.py`, its tests and job; `quick/out_widths/` the results and logs. The resamples stay on the cluster in
`adni/stage304/widths/parts/`.

## Quick check S: in simulation, does the contrastive code's smaller bias survive both scans? (added 22 December at 02:36 GMT, before its code or result)

Asked for by: "use the yao theory to see what we gain from the contrastive objective as well", and the story "we identify the code using contrastive
learning which can be used as a causal tool ... push back on this if you think this is a bad framing".

Question. In simulation the contrastive code leaves less bias than an autoencoder's (stage 123: .08 against .19-.21). Each code was read from ONE scan at a
time. On ADNI the contrastive lead was no longer clear once each model got both scans (quick checks Q and W). Does the simulation's lead survive both scans?

Codes. Stage 123's 40: 8 units (seeds 6-15) and 10 units (seeds 66-75), autoencoder and contrastive. Described: stage 136's 16 units (seeds 76-80, five each).
Sets. T1 alone and FLAIR alone (they must repeat the saved estimates), and both: the T1 and FLAIR codes side by side. The two models always have the same number of
columns, so the comparison is fair at each width.
Measure. Stage 123's effect task, unchanged (its saved settings; ten simulated studies, true effect 1). Bias = mean estimate - 1, averaged over studies and codes.
G = autoencoder - contrastive with both scans. Interval: 95%, resampling the ten codes of each model, 10,000 draws.

Gate. Every one-scan estimate equals the saved one to 1e-6.
Rule (stage 123's own lines).
  "The lead survives both scans" if G is at least .02 with its interval above 0 at 8 and at 10 units.
  "The lead is gone" if G is within .01 of 0 at both widths.
  Otherwise "not decided".
Described, no rule: how much of the one-scan gap is left; which factors' own parts (stage 96's kernel readout) each model still misses with both scans; 16 units.

Expected (moderate confidence): it survives, at about half the one-scan gap (.05 to .08). The autoencoder misses sulcal width mostly in T1 and the ventricle mostly in
FLAIR, so the other scan can fill those in. It misses burden and thickness in both.

### Result of quick check S (on the Mac, no training, 22 December, 02:37 GMT)

The gate passes: 830 saved one-scan estimates repeat within 5e-9, and stage 135's own parts within 2e-12.

| Bias left (true effect 1) | Autoencoder | Contrastive | Gap [95%] |
|---|---|---|---|
| 8 units, one scan (T1 / FLAIR) | .191 / .213 | .090 / .084 | +.102 / +.130 |
| 8 units, both scans | .156 | .075 | +.081 [+.059, +.100] |
| 10 units, one scan | .185 / .201 | .080 / .073 | +.105 / +.128 |
| 10 units, both scans | .143 | .064 | +.079 [+.068, +.089] |
| 16 units, one scan (described) | .173 / .180 | .083 / .069 | +.090 / +.111 |
| 16 units, both scans (described) | .133 | .067 | +.066 [+.053, +.078] |

**Correction, 22 December, 09:50 GMT: the autoencoder's bias above is too large.** The table uses stage 99's ten simulated studies, which were
hard on the autoencoder, and its intervals resample codes only. On 100 studies (task seeds 0-99), resampling codes and studies:
- 10 units, both scans: .113 against .062, gap +.051 [+.039, +.063]. This replaces .143, .064 and +.079.
- 10 units, one scan: .160 / .164 against .074 / .073. So .58 of the one-scan gap is left with both scans, not about two thirds.
- 16 units, both scans: .106 against .053, gap +.053 [+.039, +.065].

The rule reads the same at 10 units, and "about half the bias" holds (.55). The 8-unit rows were not re-run
(`causal/stage306/prior/headline306.py`).

With no image information the bias is .599. With the true factors it is -.005.

- **The rule reads "the lead survives both scans".** About two thirds of the one-scan gap is left (.70 and .68; .65 at 16 units). I expected about half.
- **The second scan fills in what one scan hides.** The autoencoder's own part of sulcal width rises from .13 (T1) to .54 at 10 units, and its ventricle from .13
  (FLAIR) to .78.
- **Lesion burden stays missing.** The autoencoder reads its own part at -.08 to -.02 at every width, with one scan or both. The contrastive code reads .62 to .71.
- **Complete with both scans** (no own-part direction below .40): autoencoder 0 of 10, 0 of 10 and 0 of 5; contrastive 6 of 10, 10 of 10 and 5 of 5.
- **Limit.** These are small codes (8 to 16 units). No wide autoencoder has been trained in simulation. On ADNI, autoencoders of 128 to 512 units are level with the
  contrastive code once both have both scans (checks Q and W), so this does not show that a wide autoencoder would also fail here.
- **ADNI at small widths does not simply match this.** With both scans and 20 units (stage 177, older recipe, UC Davis volume), the autoencoder was ahead at 2 mm
  by .054 [.014, .090] and behind at 1 mm by .061 [.019, .102] (two contrastive seeds). A likely reason, not tested: the simulated lesions show in both scans, while
  at 2 mm real ones show mostly in FLAIR (its 64 main patterns read .28 of lesion load's own part, T1's .05).

Files: `quick/sim/` (rule.txt, both_sim304.py, effects.json, readout.json, rules.txt). It reads stage 123's and 136's saved codes and changes nothing.

## Quick check V: do finer scans read lesions better, and does the lead come from the loss? (added 22 December at 02:43 GMT, before its code or result)

The user said "yes" to "a lesion reading from the 1 mm models and the pair of models that differ only in their loss". One CPU job, no training. People, folds,
measures, reader, resamples and seeds' median are quick check Q's.

**V1, finer scans.** Does the contrastive code read lesion load better when it is trained on 1 mm scans than on 2 mm scans?

- **Codes:** stage 290's R1_stop (1 mm, 512 units, ADNI people, stopped at 16,000 / 10,000 / 12,000 steps for seeds 42 / 1 / 2) against R_stop (2 mm), whose
  reads are quick check Q's.
- **Rule**, on FreeSurfer's lesion load with both scans side by side. Δ = 1 mm − 2 mm. "1 mm reads lesions better" if Δ is at least .05 and its interval lies above
  0. "1 mm reads them worse" is the mirror image. Otherwise "no clear difference". UC Davis lesion volume gets the same words as a second measure.
- **Described:** one scan at a time; lesion load's own part; the mean of the 192 readable measures, and where lesion load's change ranks among them; the models
  that also trained on the AMIGO people, at 1 mm (A1_stop) and 2 mm (A2_stop).
- **Limit:** the 1 mm network has one layer more and stopped at other steps. This compares two trained models, not voxel size alone.

**V2, the loss.** Is the contrastive lead on lesions, seen with one scan, due to the loss?

- **Codes:** stage 251's pair, 512 units, 2 mm, 20,000 steps: E512 (contrastive loss) and P512 (each code rebuilds its own scan). Same network, inputs, moves,
  batches and optimiser. Only the loss differs. Both see the scan and its residual, unlike R_stop and ae512.
- **Rule**, on FreeSurfer's lesion load with one scan (T1's and FLAIR's reads averaged), because that is where stage 281's pair showed a lead of .162. Δ = E512 − P512.
  - "The loss gives a lead" if Δ is at least .05 and its interval lies above 0.
  - "The loss does not explain the lead" if the top of the interval is below .081, half of that lead.
  - Both at once: "the loss gives part of the lead". Neither: "unclear".
- **Described:** T1 alone, FLAIR alone and both scans, in quick check Q's words; lesion load's own part; UC Davis volume; the mean of the 192 measures.

**Gate:** every file is 512 units wide, holds the same people in the same order, and records the step named above where it records one. With the recorded reader
settings, the one-scan means over the readable measures (whole and own parts) repeat stage 290's and stage 251's within .002. Otherwise nothing is read.

**Known before this rule:** those means, held out, whole / own part: R_stop .281 / .232, R1_stop .304 / .258, A1_stop .320 / .282, A2_stop .272 / .240, E512 .228 / .187,
P512 .231 / .188. R_stop reads lesion load at .464 (T1), .630 (FLAIR) and .645 (both). In the older 20-unit codes 1 mm read it better by .080 (T1) and .096 (FLAIR), and
UC Davis volume with both scans rose from .223 to .346 (two seeds).

**Expected** (confidence low). V1: 1 mm ahead by .03 to .08 with both scans, more in T1 alone; "better" and "no clear difference" about equally likely. V2: a lead of about
.10 in T1, little in FLAIR, so the one-scan word falls between "gives a lead" and "unclear".

### Result of quick check V (job burden-s304v, 22 December, 02:46 to 02:52 GMT; written 02:53)

The gate passed: all ten recorded means repeat exactly. R² on held-out people, median of three seeds.

**V1, finer scans: "no clear difference" on both lesion measures.**

| Both scans side by side | 1 mm (R1_stop) | 2 mm (R_stop) | Δ [95% interval] |
|---|---|---|---|
| **Lesion load** | .640 | .645 | −.005 [−.055, +.046] |
| UC Davis volume | .442 | .488 | −.045 [−.102, +.008] |
| Lesion load's own part | .417 | .443 | −.025 [−.100, +.051] |
| Mean of 192 measures | .302 | .273 | +.029 [+.019, +.039] |
| Mean of the 37 own parts | .266 | .229 | +.037 [+.025, +.047] |

- **My expectation (+.03 to +.08) was wrong.** Finer scans read the average measure a little better, and lesions no better. Lesion load's
  change ranks 172nd of 192.
- One 1 mm seed reads lesions poorly (.370; the others .640 and .654). It is the one that stopped earliest, at 10,000 steps.
- With one scan the difference is not clear either: T1 −.026 [−.089, +.024], FLAIR +.046 [−.004, +.076].
- 1 mm and the AMIGO people together (A1_stop, described): the mean of 192 rises to .323 (+.050 [+.036, +.067] over R_stop). Lesion load gains in T1
  alone (+.105 [+.044, +.152]) and does not with both scans (−.048 [−.112, +.020]).

**V2, the loss: "the loss does not explain the lead".**

| Lesion load, the pair that differs only in the loss | Contrastive (E512) | Rebuilding (P512) | Δ [95% interval] |
|---|---|---|---|
| **One scan (the rule)** | .397 | .395 | +.002 [−.051, +.055] |
| T1 alone | .303 | .282 | +.021 [−.061, +.076] |
| FLAIR alone | .503 | .521 | −.018 [−.074, +.053] |
| Both scans | .467 | .596 | −.129 [−.204, −.069] |

- **With both scans the rebuilding loss reads lesions clearly better.** The same holds for UC Davis volume (−.158 [−.205, −.095]) and for lesion load's own
  part (−.156 [−.236, −.072]).
- **So R_stop's one-scan lead over ae512 (.544 against .381) needs R_stop's own recipe.** Those two models also differ in batches, optimiser, the moves
  applied to the scans and the stopping rule. The pair shares all of these.
- **Limit:** the pair is not either loss at its best. Both see the scan and its residual and run 20,000 steps. The contrastive loss gains from the scan alone and an
  early stop (R_stop .544). The autoencoder with the scan alone and its own stop does not (ae512 .381).
- **For the paper:** on ADNI, no claim that the contrastive loss reads lesions better. The case for the contrastive loss rests on the theory and the
  simulations (quick check S).

## Quick check U: does extra width cost anything? (added 22 December at 03:11 GMT, before its code or result)

Asked for by: "is it also possible to test the effects of increasing the code width beyond the true latent factor size on causal
estimates and causal graph estimation?"

**Known already (stage 99, 1 December).** The simulated scans share 7 factors. With one scan at a time and 1,000 people, width
past 10 units changes nothing: bias .080 / .073 at 10 units, .079 / .074 at 24 and 32. The graph is found equally well too: F1
.906 / .923 at 10 units, .903 / .914 at 24, .896 / .913 at 32, against .923 with the true factors.

**New here, no training.** (1) Both scans side by side. (2) 128 units. (3) 250 people instead of 1,000, because a cost of width
should grow as people get fewer. Stage 99's codes and tasks are used unchanged.

**Codes, all contrastive unless said.**
- Comparison A, the frozen recipe: 24 and 32 units (seeds 76-80 each, ten codes) against 10 units (seeds 66-75, ten codes).
- Comparison B, the second encoder: 128 units (stage 286's five codes, seeds 166-170) against 10 units (stage 277's ten).
- Described: 8, 12 and 16 units; the second encoder at 8; the autoencoder at 8, 10 and 16; and the ten 10-unit codes with
  unrelated noise units added, up to 32 and 128 units per scan.

**Measures.**
- *Effect:* bias = mean estimate - 1 over the ten simulated studies (stage 99's kernel learner). With 250 people, the 1,000 are
  cut into four separate quarters and the four are averaged.
- *Graph:* a kernel reader learns each factor from 500 people with known values. The PC algorithm then finds the graph among the
  read factors and the tabular variables in the other 500. F1 scores its edges against the true graph (1 = perfect).

**Rule, both scans, for A and for B.** Intervals are 95%, resampling the codes, 10,000 draws.

| | Extra width costs | Extra width costs nothing | Else |
|---|---|---|---|
| Effect (1,000 people, and 250 people) | bias at least .02 higher, interval above 0 | less than .01 higher, interval ends below .02 | not decided |
| Graph (1,000 people) | F1 at least .03 lower, interval below 0 | less than .015 lower, interval ends above -.03 | not decided |

**Gate.** With one scan and 1,000 people, the estimates and F1 scores that stages 99, 123 and 136 saved repeat within 1e-6 (every
effect estimate; for the graph, the contrastive 10- and 32-unit codes).

**Expected.** A costs nothing, for the effect and the graph (confidence high at 1,000 people, moderate at 250). B costs nothing at
1,000 people (moderate) and is not decided at 250 (low). Added noise units do cost, most at 128 (moderate). Reason: the two scans'
codes must agree, so extra contrastive units can only hold more curves of the same 7 factors.

**What it cannot show.** The graph is among named factors, read with known values. Without those, the units are mixtures at every
width (HANDOFF section 4, item 8), so no graph of the factors can be read from the units, wide or narrow.

### Result of quick check U (on the Mac, no training, 22 December, 03:14 GMT; written 03:19)

**The gate as written fails, by arithmetic only.** Of 1,320 one-scan estimates, 2 differ from the saved ones by more than 1e-6 (by
.00001 and .000002). The graphs repeat exactly. On the lab PC, where stage 99 ran, those two codes repeat with no difference at
all, so it is this Mac's rounding. It is a thousand times smaller than the rule's smallest line, so the verdicts are read.

| Both scans | Codes | Bias, 1,000 people | Bias, 250 | Error of one study (RMSE), 1,000 | RMSE, 250 | Graph F1 |
|---|---|---|---|---|---|---|
| Contrastive, 8 units | 10 | .075 | .070 | .122 | .211 | .890 |
| 10 units | 10 | .064 | .049 | .115 | .203 | .912 |
| 12 units | 3 | .066 | .050 | .107 | .221 | .908 |
| 16 units | 8 | .079 | .028 | .120 | .238 | .912 |
| 24 units | 5 | .065 | .007 | .117 | .375 | .923 |
| 32 units | 5 | .070 | .011 | .122 | .469 | .907 |
| Simpler network, 8 units | 20 | .047 | .044 | .090 | .218 | .908 |
| 10 units | 10 | .039 | .034 | .087 | .225 | .914 |
| 128 units | 5 | .032 | .010 | .114 | .384 | .906 |
| Autoencoder, 8 units | 10 | .156 | .143 | .197 | .254 | .783 |
| 10 units | 10 | .143 | .112 | .186 | .259 | .772 |
| 16 units | 5 | .133 | .084 | .174 | .295 | .787 |
| True factors | | -.005 | .002 | .078 | .194 | .923 |
| Nothing from the scans | | .599 | .634 | | | |

- **The rule reads "extra width costs nothing" in all six cases.** A (24 and 32 units against 10): effect +.003 [-.008, +.015] at
  1,000 people and -.041 [-.060, -.021] at 250; graph F1 -.002 lower [-.013, +.008]. B (128 against 10): effect -.007 [-.013,
  -.001] and -.024 [-.039, -.007]; graph F1 .008 lower [.002, .014].
- **What the rule missed.** It looks only at the average over studies. With 250 people the error of a single study grows with
  width: .20 at 10 units, .38 at 24, .47 at 32; .23 against .38 at 128 in the simpler network. So "costs nothing" holds for the
  average bias and for the graph, not for the precision of a small study. The lower average bias of wide codes at 250 is not a
  gain to claim, because those estimates are so noisy. Quick check U2 tests the precision.
- **The graph also separates the two models with both scans.** Contrastive .89 to .92, autoencoder .77 to .79. For edges between
  factors and tabular variables .92 to .96 against .66 to .69 (true factors .975).
- **Correction, 22 December, 09:50 GMT.** The autoencoder rows' bias and graph scores rest on the same ten studies (see quick check S). On 50
  studies and five codes each, the graph F1 is .913 for the contrastive code and .813 for the autoencoder at 10 units (.815 at 16).
- **Noise units (described).** The added units had a third of a real unit's spread (1.0 against 3.1), so these rows understate the
  cost: graph F1 falls by .027 with units up to 32 and by .165 up to 128. The effect columns are re-run in U2 with equal spread.
- **Against what I expected:** right for A and for B at 1,000 people. At 250 people I expected B undecided, and I did not foresee
  the loss of precision in either.

Files: `quick/width/` (width304.py, effects.json, quarters.json, graphs.json, rules_u.txt).

## Quick check U2: does extra width cost precision when people are few? (added 22 December at 03:19 GMT, after U's result, before its own code or result)

**Why.** U's table suggests it, but U had no rule for it, and stage 99's learner keeps the same penalties at every width. So: new
studies, and a second learner that tunes its penalties.

**Studies, new ones.** 250 people: task seeds 10-19 in each of four new quarters of the 1,000 (40 studies). 1,000 people: task
seeds 10-29 (20 studies). Both scans.

**Codes.** A: 24 and 32 units (ten codes) against 10 units (ten). B: 128 units (five) against 10 units (ten), simpler network.

**Learners.** *Fixed:* stage 99's kernel learner. *Tuned:* the same learner, but its treatment model and outcome models choose
their penalties by cross-validation inside each training fold, from the fixed value up to 1,000 times stronger.

**Measure.** A code's RMSE over the studies, averaged over the codes. Ratio = wide / 10 units. 95% interval: resampling codes and
studies, 10,000 draws.

**Rule, for A and B, at 250 and at 1,000 people, read on the tuned learner** (the fixed one is reported beside it).
"Extra width costs precision" if the ratio is at least 1.25 with its interval above 1. "Costs no precision" if the ratio is below
1.10 and its interval ends below 1.25. Otherwise "not decided".

**Gate.** On U's own studies this code repeats U's estimates within 1e-9 (one code of each family).

**Described:** 16 units, the true factors, average bias, and noise units with a real unit's spread (fixed learner only).

**Expected.** Fixed learner at 250 people: a cost of about 2 times. Tuned learner at 250: smaller, 1.1 to 1.5 (confidence low). At
1,000 people: none for A, 1.0 to 1.3 for B.

### Result of quick check U2 (on the Mac, no training, 22 December, 03:21 GMT; written 03:22)

The gate passes: this code repeats U's estimates exactly.

| RMSE, wide / 10 units [95%] | 250 people, tuned | 250 people, fixed | 1,000 people, tuned | 1,000 people, fixed |
|---|---|---|---|---|
| A: 24 and 32 units | 1.06 [.96, 1.17] | 2.11 [1.75, 2.59] | .93 [.79, 1.06] | 1.06 [.89, 1.34] |
| B: 128 units, simpler network | 1.08 [.96, 1.20] | 1.82 [1.46, 2.29] | .97 [.83, 1.12] | 1.08 [.82, 1.37] |

- **The rule reads "extra width costs no precision" in all four cases** (tuned learner). The error of one study with 250 people is
  .20 at 10 units, .22 at 24, .21 at 32 and .21 at 128 (true factors .17).
- **With fixed penalties and 250 people it does cost:** the error doubles (.20 to .38 at 24 units and .46 at 32; .23 to .42 at
  128). So U's warning was about the learner, not about the codes.
- **Average bias does not rise with width either** (tuned, 250 people: .118 at 10 units, .106 at 24, .084 at 32; simpler network
  .062 at 10 and .058 at 128).
- **Unrelated units cost far more than real extra units.** Noise units with a real unit's spread, fixed learner, 250 people: .96 up
  to 32 units and 2.59 up to 128. That fits the reason given in U: the two scans' codes must agree, so extra contrastive units
  hold more curves of the same 7 factors.
- **Against what I expected:** right on the fixed learner (about 2 times). Wrong on the tuned one, where I expected a cost of 1.1 to
  1.5 times.

**What U and U2 say together.** The theorem needs the exact width, which nobody knows for real scans. In this simulation, going too
wide is safe: up to 128 units for 7 factors, neither the effect nor the graph gets worse, if the adjustment tunes its penalties. Going
too narrow is the risk: 8-unit codes are complete in 6 of 10 runs. **Limits:** one simulated dataset with 7 factors, and the graph
is among factors read with known values.

Files: `quick/width/` (width304b.py, u2_250.json, u2_1000.json, gate_u2.json, rules_u2.txt).

## Limits

The treatment and outcome are simulated, so this says nothing about a real treatment. The two models also differ in
training set-up, not only in the loss (experiment 9). FreeSurfer's lesion volume comes from the T1 scan and is itself an
estimate.

## Files

`causal/stage304/` on the PC and `stage304/`, `adni/stage304/` on the cluster. `prior/` holds the first version of the rules,
the fixed list of measures, and the sizing scripts with their output (`size*.py` and `reader.py` belong to the first version).
Reads stages 112, 175, 177, 187, 272, 281 and 288 without changing them.
