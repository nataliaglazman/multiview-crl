# Stage 304: on real scans, what does the autoencoder's weaker lesion reading cost?

Rules written 22 December 2026 at 01:38 GMT, before any code or result of this stage. Desktop session 43e31927. The
user: "yes, write the rules for both causal tests". **Nothing runs until the user has checked these rules, and the
cluster job needs a separate OK.** No training. This is experiment 7 of the MVP paper draft.

## Question

Take real ADNI scans and let each person's real white-matter lesion load drive a simulated treatment and a simulated
outcome. Lesion load is then the only confounder, and the true effect is known. After adjusting for a code learned from
the scans, which code leaves more bias, and is the gap what the cost rule says?

- **Contrastive code:** stage 281's best code (R_stop), 512 units per scan, seeds 42, 1 and 2.
- **Autoencoder code:** the same network trained to rebuild the scan (ae512), 512 units per scan, the same seeds.
- **Cost rule:** extra bias = price × unread share. The unread share is 1 − R² of lesion load read from the code. The
  price here is the bias left when nothing is adjusted for.

## What is already known (22 December, before these rules)

Stage 281's reads on the 272 held-out people, **one scan at a time**, averaged over T1 and FLAIR:

| R² | Contrastive | Autoencoder | Scan's 64 main patterns | Untrained network |
|---|---|---|---|---|
| Lesion load | .544 | .381 | .372 | .227 |
| Right lateral ventricle | .812 | .803 | .763 | .647 |

- **Both scans together have not been read with these codes, and the lead may not survive.** With older 20-unit codes
  (stage 177, another lesion measure) the contrastive code led on each scan alone. With both scans' codes side by side
  the autoencoder read lesions better, .277 against .223. Its two codes add to each other. The contrastive code's two
  mostly repeat each other.
- Stage 112b ran a like test with 14- to 20-unit contrastive codes. The scan's 64 main patterns did as well or better.
- No effect has been estimated with either 512-unit code.

## Design

- **People:** stage 281's 982 with FreeSurfer measures. 710 were trained on and 272 held out. Every result is computed
  on the 272.
- **Measures:** lesion load is FreeSurfer's white-matter hypointensity volume (ST128SV), on a log scale with head size
  removed, as in stage 281. The **control** is the right lateral ventricle (ST96SV), which both codes read alike. Each
  is scaled to mean 0 and SD 1.
- **Tasks:** 200 simulated studies per measure M (seeds 0–199), the same for every code. Treatment is given with
  probability .1 + .8 × logistic(M). Outcome = M + treatment + random noise (SD 1). The true effect is 1.
- **Two ways of adjusting:** *one scan* (T1 code or FLAIR code alone, the two results averaged) and *both scans* (the
  two codes side by side).
- **Estimator:** stage 281's reader predicts treatment and outcome from the code, in five folds over the 982, so no one
  is predicted by a reader that saw them. The effect is the slope of what is left of the outcome on what is left of
  the treatment, in the 272. Stage 112b's estimator is not used: its fixed settings suit 14 to 20 units and would
  overfit 512.
- **Also adjusted for, described only:** the scan's 64 main patterns, the untrained network, and lesion volume from the
  UC Davis measure (376 held-out people).

**What is computed.** Bias is the mean estimate minus 1, averaged over seeds. `D` = bias with the autoencoder code −
bias with the contrastive code. Intervals are 95%, from 10,000 resamples of the 272 people, the same for every code
(`default_rng(304)`).

## Rules

- **R1, one scan.** "The autoencoder costs more" if D is .03 or more, its interval lies above 0, and all nine pairs of
  seeds agree in sign. "The contrastive code costs more" is the mirror image. Otherwise "no clear difference".
- **R2, both scans.** The same rule on the side-by-side codes, with its own word.
- **R3, the size (one scan).** "The rule gives the size" if the whole interval of D − price × (autoencoder's unread
  share − contrastive's) lies inside ±.05. Otherwise "it does not" if the interval lies wholly outside ±.05, or
  "unresolved".
- **R4, the control (one scan).** On the ventricle, D's interval lies inside ±.05. If not, any gap in R1 is not
  special to lesions and is reported that way.

| Result | What the paper may say |
|---|---|
| R1 and R2: the autoencoder costs more | On real scans the autoencoder loses lesion content, and that loss biases an effect estimate. |
| R1 only | True when one scan is used. With both scans, the autoencoder's two codes make up for it. |
| R2: the contrastive code costs more | The advantage reverses with both scans. Section 4.4 must say so. |
| R1: no clear difference | Section 4.4 reports how well the codes read, and makes no causal claim. |
| R3 passes | The cost rule may be quoted for real scans, with R1's result. |

## Predictions, fixed now

- **One scan:** bias about .31 contrastive, .42 autoencoder, .65 with no adjustment. D is about .11, a quarter less
  bias with the contrastive code. R1, R3 and R4 pass (confidence fairly high).
- **Both scans:** a smaller gap, and it may vanish or reverse. I have no firm expectation.

## Can the test see it? (made-up data only, `prior/`)

Made-up codes with stage 281's people, width and reading levels, and a stand-in for its reader.

| | Result |
|---|---|
| A gap of the expected size | R1 found it in 47 of 48 data sets |
| No gap | R1 fired in 0 of 24 |
| The rule is true | R3 passed in 24 of 24 |
| Two codes that read the control alike | R4 passed in 22 of 24 |

D's interval is about ±.06, so a gap under about .08 will often read "no clear difference". The test cannot show that
two codes cost the same.

## Gates (any failure stops the stage)

1. The six code files are stage 281's, by checksum, at steps 8,000 / 16,000 / 8,000 for the contrastive code.
2. The one-scan reads of both measures match stage 281's within .002.
3. Adjusting for the true measure leaves a bias within ±.03. Adjusting for nothing leaves .3 or more.
4. Before the job: with the real reader on made-up data, R1 fires in at most 2 of 40 data sets with no gap and in at
   least 32 of 40 with the expected gap. If not, the margins change here first, with the date.
5. **Privacy:** the job writes group results only (bias, reads, intervals). No names, subject IDs or per-person values
   leave the cluster.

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

**For the rules above, which stay as written:** with both scans the cost rule now predicts a leftover bias of about .23 and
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

## Limits

The treatment and outcome are simulated, so this says nothing about a real treatment. The two models also differ in
training set-up, not only in the loss (experiment 9). FreeSurfer's lesion volume comes from the T1 scan and is itself an
estimate.

## Files

Writes `causal/stage304/` on the PC and, if the job is approved, `adni/stage304/` on the cluster. `prior/` holds the
sizing scripts and their output. Reads stages 112, 175, 177, 187, 272 and 281 without changing them.
