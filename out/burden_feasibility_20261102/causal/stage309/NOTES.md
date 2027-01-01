# Stage 309: does the contrastive loss alone give a code something a rebuilding code lacks, and do both scans show it?

Rules written 22 December 2026 at 11:44 GMT, before any code or result of this stage. Desktop session b0feb7a8, a fork of session
43e31927. Asked "Want me to write the rules for these two checks, the loss-only comparison and the follow-up-visit test? This only writes
the rules and runs nothing.", the user: "yes for both". Nothing is built or submitted until the user says so. The second check is stage 310.

## Question

On ADNI the best contrastive code holds content that the best autoencoder code lacks (stage 287), and no label names it. Two things are open.

1. **Is it the loss?** Those two models also differ in how scans were moved, how batches were made, the optimiser and when training stopped.
2. **Is it what the two scans share?** The theory says a contrastive code keeps shared content. Stage 291 found that this extra hardly
   carries from T1 to FLAIR. The user: "how can this be if the codes are perfectly aligned?" They are not perfectly aligned. But stage
   291's way of cutting out the extra can also hide shared content (shown below), so the question needs a fair test.

**Words used here.**
- *E512 and P512:* one network, the same inputs, moves, batches, optimiser and 20,000 steps, 512 units (stage 251). E512 has the
  contrastive loss, P512 has to rebuild the scan. Only the loss differs.
- *R_stop and ae512:* the best contrastive code (stage 272) and the best autoencoder code (stage 175). Both read the scan alone, 512 units.
- *Run:* one training run. Every model has three (seeds 42, 1, 2).
- *New people:* the 431 people (275 validation, 156 test) that no network trained on. Every rule is read on them. *Trained-on people:* 1,121.
- *Leading patterns:* a code's top 20 principal components for one scan type, fitted on the trained-on people.
- *Gap:* how well another run of the same model predicts a code's leading patterns, minus how well the other model does (stage 287's G and
  its reader, unchanged). Above 0, the code reliably holds something the other model lacks.
- *Extra:* what is left of a code's leading patterns after taking out what the other model predicts.

## Already known (before these rules)

Share of the leading patterns that another run predicts, new people (stage 291):

| | From the same scan type | From the other scan type |
|---|---|---|
| Whole contrastive code (R_stop) | .810 | .681 |
| Whole autoencoder code (ae512) | .805 | .499 |
| Contrastive extra, stage 291's cut | .204 | .017 |
| Autoencoder extra, stage 291's cut | .341 | .032 |

- Stage 287's gaps: +.129 [+.128, +.142] for R_stop against ae512, +.171 the other way. No gap between E512 and P512 has been computed.
- Runs of E512 agree .917, runs of P512 .957 (all people, stage 260). E512 memorises trained-on people and P512 does not. So the rules
  read new people only. E512 predicts R_stop's leading patterns at .868 (all people, stage 272).
- **A noisier model looks poorer than it is.** Made-up data, both models holding the same content, runs agreeing .918 and .957: the noisier
  model's gap reads −.025 and the steadier one's +.024. With two extra things planted in the noisier model its gap reads +.076 to +.081
  (`prior/mismatch.py`). So a gap for E512 is harder to get than it should be, and one for P512 is easier.
- **Stage 291's cut can hide shared content.** It took out of the T1 code what the other model's T1 code predicts, and out of the FLAIR code
  what its FLAIR code predicts. Those are different things. Made-up data in which the contrastive codes are perfectly aligned
  (`prior/cut309.py`): that cut gives .262 to .304 from the same scan and only .067 to .088 from the other scan, when the other model's two
  codes hold different things. Taking the same things out of both gives equal numbers (.147 and .147; .117 and .119), as it should.

## Rules

| Rule | Read | Yes | No |
|---|---|---|---|
| **1. The loss alone does it** | E512's gap against P512 | .03 or more, 95% interval above 0 | anything else reads "not shown" |
| **2. It explains the best model** | how well E512 predicts R_stop's leading patterns, minus how well P512 does | .03 or more, interval above 0 | anything else reads "not shown" |
| **3. Both scans show it** | the extra with **the same cut**: out of each T1 and FLAIR code, take what the other model's two codes together predict. *Same* = another run, same scan type. *Other* = another run, other scan type | *other* is .05 or more, its interval is above 0, and it is at least half of *same* | *other* is below a quarter of *same* reads "tied to one scan type". Between the two: "partly" |

- Rule 3 is read for R_stop against ae512 first, because that is the pair behind the .204 and .017. Then for E512 against P512.
- If *same* is below .05 there is no repeatable extra left, and rule 3 reads "nothing to test".
- The mirror of rule 1, P512's gap against E512, needs .055 or more, because noise alone gives it about .025.
- "Not shown" is not "no": noise can hide a true gap of up to about .025.
- Margin .03 is stage 287's (its noise reached .001 when both models were equally steady). Intervals: 1,000 resamples of the new people.

## Checks before anything is read

1. Stage 287's two gaps repeat (.1287 and .1712, within .002), and stage 291's four extra numbers repeat with the old cut (within .002).
2. All twelve exports hold the same 1,552 people in the same order. E512 and P512 are at step 20,000, R_stop at its stops (8,000, 16,000, 8,000).
3. The same-cut code returns equal *same* and *other* on the made-up aligned data (within .02).
4. No subject ID in anything that leaves the cluster.

## Described, no verdict

- Both gaps at 10,000 steps, and with the leading 64 patterns.
- Rule 3's numbers for the autoencoders' extra, and for T1 and FLAIR apart.

## What each result would mean for the paper

| Rule 1 | Rule 3 | Reading |
|---|---|---|
| yes | yes | With real scans and no label, the contrastive loss by itself keeps shared content that rebuilding drops. This is what the theory says. |
| yes | partly, or tied to one scan type | The loss changes what is kept, but the extra is not mainly shared content. It does not support the theory's promise. |
| not shown | any | The extra in stage 287 may come from the training recipe. The paper does not credit the loss. |

No result here says that the extra is biology, that it matters for a treatment effect, or that it is a discovery.

## Expected (before any result)

- Rule 1: yes (about 85%), gap +.08 to +.20. Its mirror: yes (about 80%).
- Rule 2: yes (about 75%).
- Rule 3: partly (about 45%), tied to one scan type (30%), yes (25%). On new people the whole code carries at .681 against .810, so I
  expect the fair cut to raise .017 clearly, but not up to the same-scan number.

## Runs as

One CPU job on the cluster, about ten minutes. It reads saved codes and trains nothing. Codes: `adni/stage251/exports/`
(`…_aeenc_s*`, `…_aerecon_s*`), `adni/stage272/exports_ckpt/`, `adni/stage175/ae96_u512_s*/trained.npz`. Only group results come back.

## What it cannot show

- E512 and P512 are not the best model of either kind. They are a fair pair, not a contest.
- Only the leading 20 patterns are read. Something small beyond them is missed.
- The reader for rule 3 is linear, so the same content stored in a bent form can read low. For stage 287's gap, stage 289 ruled out a smooth
  bend as the explanation.

## Side look, 22 December: which labelled features does each model read better? (not part of the rules)

The user: "i would also probably need to see the breakdown of the features to judge this", then "can we also do something similar for the
more narrow models? like the models that are 256, 128 and 64 units wide". From the saved results of stages 281 and 304; nothing new was run.
FreeSurfer's 253 brain measures, new people. Mean R² contrastive / autoencoder, then clear leads contrastive to autoencoder (a lead of .05 or
more with its 95% interval clear of 0):

| | 512 units | 256 units | 128 units |
|---|---|---|---|
| Both scans, 205 measures of cortex areas | .19 / .20, 3 to 16 | .18 / .19, 5 to 15 | .19 / .19, 7 to 6 |
| Both scans, the other 48 | .39 / .37, 10 to 0 | .40 / .36, 10 to 0 | .39 / .36, 8 to 0 |
| Both scans, all 253 | .23 / .23, 13 to 16 | .22 / .22, 15 to 15 | .23 / .22, 15 to 6 |
| One scan, all 253 | .23 / .20, 48 to 0 | .23 / .19, 68 to 0 | .22 / .19, 53 to 0 |

- The types were set by anatomy, but after the averages were known. This is a description, not a test. The people are the same at every width.
- Lesion load goes the other way with width: contrastive .65, .57, .54 with both scans, autoencoder .58 at all three (stage 304, check W).
- **Not opened: the 64-unit results.** Stage 304 asks for a written rule before anyone reads lesion load there. The codes exist (stage 288's
  contrastive, stage 175's autoencoder). The 155 labels that are not FreeSurfer's have only been read with one scan, at 512 units.
- Scripts and the full list: `prior/breakdown/`.

## Result (22 December, run 12:01 to 12:03 GMT, `burden-s309`; all checks pass)

| Rule | Read | Word |
|---|---|---|
| 1. The loss alone does it | E512's gap against P512 **+.077** [+.076, +.085] | **yes** |
| Mirror (needs .055) | P512's gap against E512 **+.090** [+.089, +.096] | **yes** |
| 2. It explains the best model | R_stop's leading patterns: E512 .842, P512 .834, difference **+.008** [+.004, +.013] | **not shown** |
| 3. Both scans show it, R_stop against ae512 | same scan type **.267** [.254, .276], other **.015** [.007, .018] | **tied to one scan type** |
| 3. Both scans show it, E512 against P512 | same scan type **.172** [.162, .178], other **−.001** [−.006, −.001] | **tied to one scan type** |

**Reading (the table above, "yes" and "tied to one scan type"):** the loss changes what is kept, but the extra is not shared content. It does
not support the theory's promise, and rule 2 means the paper does not credit the loss for what the best contrastive model holds alone.

- **Stage 291's cut was not the reason.** I had warned that its low number (.017) could come from the way the extra was cut. With the fair cut
  it is .015. So the finding stands: what R_stop holds alone comes back in another run on the same scan type and hardly at all on the other.
- **What this says about the two models.** The content that both scans show is in both models. The contrastive code has it in each scan's
  code. The autoencoder has it spread over its two codes. That fits the reads: a clear contrastive lead with one scan, about even with both.
- The autoencoders' extras behave the same way: ae512 .259 and .025, P512 .131 and .037.
- **Check 3 was weaker than planned.** With three rebuilding runs instead of one, the first made-up world leaves nothing after the same cut (0
  and 0). The second still tests it (.055 and .055). The old cut splits the same worlds .254 to .074 and .186 to .088, as before.
- Described: at 10,000 steps the gaps are +.071 and +.100. With 64 patterns +.135 and +.133. T1 and FLAIR alone agree with the averages.

**Against my expectations:** rule 1 and its mirror came out as expected, at the low end (+.077 against +.08 to +.20). I was wrong on rule 2 (expected
yes, 75%) and on rule 3 (I expected the fair cut to raise .017 clearly).

**Limits:** the leading 20 patterns only, a linear reader for rule 3, one dataset. Something small or stored in a bent form would be missed.
Files: `score309.py`, `test_score309.py` (7 tests), `job_s309.sh`, `submit_s309.sh`, `out/`.
