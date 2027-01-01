# Stage 314: are the contrastive model's two codes read badly, and what reads faint features better? (ADNI, saved codes)

Rules written 22 Dec 2026 at 12:29 GMT (desktop session b0feb7a8), before any code of this stage and any of its results. The user: "yes" to "Want
me to write the rules for this reading check, then run it as one CPU job on the saved ADNI codes, with no training?", then "i dont want to
push on the lesions alone, but on generally smaller/fainter features in one/both images". No training. One CPU job. Only group results leave
the cluster.

## Why

- With both scans the two models have read the brain about equally: .273 (contrastive) and .283 (autoencoder) on average. "Both scans" has always
  meant the T1 code and the FLAIR code side by side, 1,024 numbers a person.
- Seen today in stage 304's saved results: side by side adds nothing to the contrastive code (T1 alone .295, both .273), but helps the autoencoder
  (.257, .283). For lesion load, side by side is below the better single scan in 13 of 15 contrastive runs and in 1 of 6 rebuilding runs.
- The contrastive loss trains the two codes to match. So they can be averaged, unit by unit, into one code of 512 numbers. Nobody has tried this
  on the whole-brain codes. On region codes the average landed between the two scans (stage 213).

## Words

- **Contrastive:** R_stop, 512 units (stage 272). **Autoencoder:** ae512 (stage 175). Runs 42, 1 and 2 of each.
- **Read:** stage 304's reader, people, folds and resamples, unchanged. R² on 272 people no model was trained on (376 for UC Davis lesion volume).
- **Average:** the mean over the 192 FreeSurfer measures that the scans' own patterns read (stage 281's list). Each measure's R² is the middle of
  the three runs.
- **Five ways to read two scans:** (1) T1 alone; (2) FLAIR alone; (3) side by side; (4) **averaged code:** each unit is standardized in each scan
  on the 1,121 trained-on people, then the two scans are averaged; (5) **averaged votes:** the T1 prediction and the FLAIR prediction, averaged.
- **Best way:** picked for each run, table and fold among the five, by the average leave-one-out R² of the reader's linear step over the people the
  fold is fitted on, counting only those no model was trained on. The people being scored never take part in the pick.
- **Strength of a feature in a scan:** the share of the differences between people's scans that goes with what is particular to the feature (its
  own part: what the table's top five components leave). In numbers: the squared change of the scan per standard deviation of the own part,
  summed over the brain's voxels, less what chance gives, over the scans' total variance. 2 mm scans, the 982 people. A feature's strength
  is the larger of its T1 and FLAIR values.
- **Faint third:** the 64 of the 192 measures with the smallest strength. This is the yardstick for "small or faint features". It uses no model.
- **One-sided feature:** its strength in one scan is at least twice that in the other.

## The rules

1. **Does averaging the two codes help?** Contrastive, average: averaged code minus side by side. At least +.01 with the 95% interval above 0:
   **averaging helps**. At most −.01 with the interval below 0: **averaging costs**. Otherwise **no clear difference**.
2. **Who is ahead with both scans, each read its best way?** Contrastive minus autoencoder, average. At least +.01, interval above 0: **contrastive
   ahead**. At most −.01, interval below 0: **autoencoder ahead**. Otherwise **about even**.
3. **Do the two kinds of training add to each other?** A mixed code of 768 units: the averaged contrastive code (256 units) and the autoencoder's
   T1 and FLAIR codes (256 each; stage 288's runs). Joining any two networks helps by itself, so it is held against the better of two
   controls: one contrastive run averaged beside a second contrastive run's two codes, and two autoencoder runs, all four codes side by side. At least
   +.01, interval above 0: **they add to each other**. Otherwise **no more than a second run does**.

**Second measure** for each rule, same words and margins: the average over the faint third.

Intervals: the 1,000 resamples of the scored people, paired. They do not cover differences between training runs; the three runs are shown.

## Described, no rule

- By type of feature; own parts; lesion load; UC Davis lesion volume; one-sided features; how the reading follows strength (rank correlation).
- The averaged code with a quarter and with three quarters of the weight on T1.
- The same five ways for the 1 mm contrastive code (R1), with extra people (A2), with both (A1), for stage 251's pair E512 and P512, and at 256, 128 and 64
  units.
- Lesion bias left in stage 304's simulated study after adjusting for the averaged code.

## My explanation, and what would prove it wrong

"The contrastive codes mostly repeat each other, so side by side adds numbers but little information, and extra numbers cost."

- **A, useless numbers.** The T1 code beside the FLAIR code of another person (shuffled among trained-on people and among new people). If this reads less than .01
  below T1 alone, useless numbers are nearly free and the explanation is wrong.
- **B, a rival.** On people the model was trained on, the two codes match too well. The reader is fitted mostly on them, and learns to trust small
  differences between the codes that are large in new people. This predicts that side by side beats T1 alone on trained-on people and loses to
  it on new ones, for the contrastive model only.

## Checks (if one fails, nothing is read)

- T1 alone, FLAIR alone and side by side repeat the saved reads of stages 304 and 312 within .002, for every code and table.
- Tests on made-up data, before the job: averaging gains when two codes match and carry separate noise; it loses when they do not match; identical
  codes read the same every way; the leave-one-out formula equals leaving each person out; a planted faint feature gets the smaller strength.

## Expected, written before any result

- Not blind: T1 alone (.295) is already above side by side (.273) and above the autoencoder's best so far (.283).
- Rule 1: helps, 75%. About .30 (.285 to .315). Rule 2: contrastive ahead, 60%. About .305 against .290. Rule 3: they add, 50%.
- Faint third: the same words as the average, 65%.
- The averaged code reads less than side by side for the autoencoder, 90% (its units are not trained to match).
- Lesion load: averaged and side by side within .05 of each other, 85%.
- A: at least .01 is lost, in both models, 65%. B: the pattern appears, 40%.
- Strength: fainter features are read less, by both models (rank correlation at least +.3), 75%.

## What follows

- "Averaging helps" and "contrastive ahead": the picture's both-scans half is redrawn with each model's best way, and "about even with both scans" is
  withdrawn. Any other outcome: it stands, now tested.
- "They add to each other": worth proposing one model with both kinds of training, a part both scans share and a part for each scan. That needs a GPU
  and the user's yes. Otherwise drop it.
- The faint third becomes the yardstick for later levers (stage 305's regions first).

## Before the job (12:39 GMT; the rules above are unchanged)

- **Tests:** 8 of 8 pass on made-up data. One check above was worded too strongly: with ideal matched codes, averaging beats one scan, but side by side does
  as well as averaging, because the reader finds the average by itself.
- **Can my explanations make the pattern we see?** (`toy314.py`: 512 units, 710 trained-on and 272 new people, two draws each; R² on new people.)

| Made-up codes | T1 | FLAIR | side by side | averaged code | averaged votes | T1 beside another person's FLAIR |
|---|---|---|---|---|---|---|
| Match, separate noise | .714, .679 | .716, .678 | .712, .678 | .717, .683 | .727, .692 | .688, .643 |
| Match, and trained-on people memorised | .726, .705 | .721, .705 | .723, .703 | .735, .718 | .735, .717 | .693, .673 |
| No match, each holds half | .341, .284 | .331, .359 | .709, .674 | .697, .662 | .497, .471 | .315, .254 |

- Both explanations give "side by side adds nothing" (−.001 to −.003). Neither gives a loss as large as the .022 seen in the real codes. Useless numbers cost
  .03 to .04 here.
- Averaging gains only .003 to .013 over one scan here. So on the real codes I would expect a small gain over T1 alone, not a large one.

## Result (job `burden-s314`, 12:40 to 12:48 GMT; read 12:49, written 12:52; all 119 checks pass with no miss; no subject ID in the outputs)

| R² on new people, middle of three runs | T1 | FLAIR | side by side | averaged code | averaged votes | best way |
|---|---|---|---|---|---|---|
| Contrastive, average of 192 | .295 | .275 | .273 | .307 | .311 | **.311** |
| Autoencoder, average of 192 | .257 | .235 | .283 | .277 | .278 | **.283** |
| Contrastive, faint third | .251 | .232 | .233 | .261 | .265 | **.265** |
| Autoencoder, faint third | .224 | .195 | .243 | .237 | .237 | **.242** |

- **Rule 1: averaging helps.** +.034 [+.026, +.042]; faint third +.028 [+.020, +.037].
- **Rule 2: contrastive ahead.** +.028 [+.012, +.045]; faint third +.023 [+.003, +.043]. All 15 fold-and-run picks are the votes for the contrastive
  model; 14 of 15 are side by side for the autoencoder. Clear leads among FreeSurfer's 253 measures: **40 to 0** (side by side 13 to 16). At 256, 128
  and 64 units: +.036, +.023, +.019, all with the interval above 0; clear leads 48 to 2, 27 to 2, 27 to 2.
- **Rule 3: no more than a second run does.** +.009 [−.002, +.023]; faint third +.005 [−.009, +.021]. The mixed code (.294) reads less than the
  contrastive model alone (.311). Described: own parts +.018 [+.002, +.034], lesion load +.048 [−.006, +.112].
- **So, as the rules say:** "about even with both scans" is withdrawn; the picture is redrawn (`plots314.py`, `out/contrastive_vs_autoencoder_best_way.png`);
  one model with both kinds of training is dropped; the faint third is the yardstick for stage 305's regions.
- **What this does not show: that the loss is the reason.** In the pair that differs only in the loss (E512, P512; both at step 20,000) the rebuilding model is
  ahead, .276 against .251. E512's two codes match at .98 on trained-on people and .68 on new ones (R_stop .96 and .85). Stage 313's 1 mm pair,
  each at its own best step, is the fair test.
- **Lesion load does not gain from averaging:** contrastive .645 side by side, .622 averaged; UC Davis .488, .449. Best single read: the 1 mm code with extra
  people, a quarter of the weight on T1, .686 (FLAIR alone .675). Bias left (nothing adjusted .628): side by side .277, averaged .265; the 1 mm code with
  extra people .265 side by side, .253 averaged, .237 from FLAIR alone; autoencoder .304.

### My explanations

- **A stands.** T1 beside another person's FLAIR code reads .050 less than T1 alone (autoencoder .024): extra numbers cost.
- **B's pattern does not appear as written:** on trained-on people side by side does not beat T1 alone (.286, .292). But averaging gains mostly on new
  people (+.034, against +.007 on trained-on people), where the two codes match less.

### Faint features (described; the lines marked * were checked after the results)

- **Fainter features are read less, by both models.** Rank correlation of a feature's strength with the read of its own part, 253 features: contrastive .62
  [.53, .70], autoencoder .61. With the whole measure: .34, .32.
- * Own part read, faint / middle / strong third: contrastive .053 / .091 / .189, autoencoder .051 / .090 / .166.
- * Not the labels' noise: strength and FreeSurfer's repeatability are unrelated (.03), and .64 is left when repeatability is taken out. A repeat
  reading 9 to 15 months later predicts the first with R² .87 / .85 / .85 in the three thirds (1,665 pairs of visits in ADNI's table; `repeat_run.py`).
- * Not one type against another: inside cortex surface area .58, thickness .57, volume .51. Inside 14 deep-grey measures only .10.
- Lesion load is not faint by this yardstick (171st of 192 from the faintest). 23 of the 192 show mostly in T1 and 1 mostly in FLAIR. FreeSurfer
  measures from T1, so this list says little about what only FLAIR shows.
- Caution: on simulated scans no such measure put weak features of different kinds in the right order (stage 297).

| Both scans, best way (difference from the 2 mm code) | average | faint third | faint third, own parts |
|---|---|---|---|
| Contrastive, 2 mm (R_stop) | .311 | .265 | .053 |
| 1 mm (R1) | .327 (+.016 [+.005, +.026]) | .284 (+.019 [+.004, +.030]) | .076 (+.024 [+.019, +.030]) |
| 2 mm, extra people (A2) | .295 (−.016 [−.036, +.003]) | .248 (−.017 [−.042, +.004]) | .059 (+.007 [+.002, +.012]) |
| 1 mm, extra people (A1) | .336 (+.025 [+.007, +.042]) | .289 (+.024 [+.001, +.044]) | .089 (+.036 [+.029, +.044]) |

### Against what I expected

Right: rule 1, rule 2, the same words on the faint third, the autoencoder losing from averaging, lesion load within .05, A, strength. Wrong: B. Rule 3 was
an even bet and failed.

### Follow-up: why does 1 mm add so little? (22 Dec, 13:50; look-ups in saved results and logs, no job, no rule)

The user asked whether memorisation explains it, and what else could. R1 and A1 are the 1 mm models without and with the extra people; R_stop and A2 the
2 mm ones. All R² on lesion load are the middle of three runs.

- **Memorisation shows in T1, not in FLAIR.** Lesion load (FreeSurfer) on trained-on / new people: R1 T1 .633 / .437, FLAIR .672 / .676; A1 T1 .683 / .569,
  FLAIR .689 / .675; R_stop T1 .619 / .464, FLAIR .686 / .630. UC Davis volume: R1 T1 .482 / .349, FLAIR .541 / .525; A1 T1 .550 / .420, FLAIR .594 / .513.
  The average of the 192 measures does not fall (R1 T1 .305 / .306). R1 seed 1 reads only .50 from FLAIR even on trained-on people.
- **The matching is nearly solved without training.** The right person's scan among 32 people no model saw: an untrained network finds it .91 to .94 of the
  time at 2 mm and .89 to .95 at 1 mm. Among all 275: untrained .76 to .87, and .993 to 1.000 at step 2,000, at both sizes.
- **The random shift was not the same size.** `--jitter 3` counts voxels: up to 6 mm at 2 mm, but up to 3 mm in R1 and A1 (all twelve logs checked). Stage 157
  used `--jitter 6` at 1 mm for this reason; stage 276 did not, and does not say so. It may add to R1's larger drop (.294 against .180). Not tested. **A new
  1 mm run should use `--jitter 6`.** Stage 313's 1 mm autoencoder uses 3, like R1, so that pair stays matched.
- **The same space before the code.** Four convolutions at 2 mm and five at 1 mm both end in 6³ cells of 64 channels: 64 numbers for each 32 mm cube.
- **Fine detail in the scans themselves.** With no trained network, stages 190, 217, 243 and 247 found no gain from 1 mm. Stage 245: the 1 mm-only part alone
  reads deep grey .061 from T1 and .019 from FLAIR.
- **1 mm minus 2 mm, best way:** +.016 [+.005, +.026] without the extra people; +.041 [+.030, +.050] with them (A1 − A2), partly because A2 reads less than
  R_stop. Cortex thickness (33 readable measures) gains no more than the rest: +.012 [−.008, +.027].
- **One region is a harder match at the same width** (32 units, 2 mm): held-out loss at the best step .228 (middle of stage 305's 48 runs), against .060 to
  .071 for the whole brain.
