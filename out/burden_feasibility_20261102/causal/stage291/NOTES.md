# Stage 291 — Does each model's distinctive information carry between scans?

Rules fixed 21 Dec 2026 before any new scores. Experiment 1 requested with experiment 2.
No encoder training. Stages 281 and 287 are known. Stage 287's differences on the leading
20 components were .129 for the contrastive model and .171 for the autoencoder. Individual
directions were unstable. A correlation map cannot establish what is shared across scans.

## People and parts

Use stage 287's loader, same subjects, both T1 and FLAIR. R is the scan-only contrastive
model at its validation stop (8,000 / 16,000 / 8,000 for seeds 42 / 1 / 2). A is ae512,
the autoencoder that rebuilds each scan separately. Work in both directions.

For each seed and scan, standardise the 512 units on 1,121 training people and take the
leading 20 principal components (orthogonal directions ordered by variance), scaled to unit
training variance. Predict that block from all 512 units of the other model in the same scan,
fitting ridge regression on training people only. Ridge shrinks regression coefficients.
Choose its penalty per target by leave-one-out squared error from 0.01, 0.1, 1, 10, 100,
1,000 and 10,000, after standardising inputs on the fit. Use this same linear reader throughout.
The linear and kernel gaps in stage 287 differed by about .003. This is a new test, not an
exact reproduction of its kernel score.

For the 431 new people keep the whole block, the predicted part (common to the extent
this reader can recover it), and the residual (whole minus predicted, called distinctive).
Report the held-out variance and prediction R². These are two directional decompositions.
Residuals can contain noise, curvature or errors from fitting the other model. Neither a
residual nor a count of dimensions proves that the other model lacks information.

## Test on new people

Use five fixed shuffled folds (seed 290) of the 431 new people. Fit on four and predict
the fifth. All matches use different target and source training seeds. Pair R and A by
seed for subtraction, then repeat with the A list shifted by one and two places so a shared
subtractor cannot by itself create agreement between two runs. In each pairing use the
inverse matching for A. Analyse blocks together, without matching individual directions.

For each model, part and pairing compute the mean over six ordered seed pairs and both
scan directions of pooled R² (one minus summed squared errors over total centred sum of
squares). Report each direction separately too.

* S is same-scan prediction across seeds, T1 to T1 and FLAIR to FLAIR.
* X is cross-scan prediction across seeds, T1 to FLAIR and the reverse. It measures
  reproducible cross-scan predictability. S minus X describes the loss on switching scan.
* Primary contrast D is X of R's residual minus X of A's residual. Average across the three
  pairings. Use 1,000 paired resamples of people with replacement (seed 290), recomputing
  R² from fixed out-of-fold predictions. Report percentile 95% intervals. These intervals
  describe people, not uncertainty across random training seeds.

Rule X. Require residual S at least .05 in both models to compare reproducible parts.
Call R higher if D is at least .03, its interval is above zero, R's X is at least .05
with interval above zero, and D is positive in every pairing. Reverse for A.
Call similar only if D's interval lies within ±.03. Otherwise unresolved.
The margins are practical choices, not calibrated null quantiles. An advantage need
not imply a higher fraction of transferable variation if S also differs.

Descriptive checks on each part, same-seed subtraction only, five folds among eligible
new people only. Average the two views and take the median across seeds. Read all 661
stage 281 features, with its clinical adjustment for acquisition fitted inside each fold.
Report feature and family scores. Check acquisition (site and protocol indicators etc.)
as a pooled multi-output target. Repeat S and X for the residuals after regressing out
acquisition from source and target inside each fold on new people with acquisition data.
Report adjusted D for this pairing. If it changes sign, flag acquisition sensitivity.
No label or acquisition result changes rule X. Poor predictability does not prove absence.

## Gates and expectation

Require matching unique IDs across exports, bank order, 1,121 / 275 / 156, recorded steps,
finite 512-wide views, full leading rank, parts summing to the target, the stage 281
feature inventory (253 twice on 710 + 272 people and 155 eligible clinical labels),
finite primary scores and no IDs in outputs. Fail closed. Check with synthetic shared
and scan-specific factors, including reversing the roles and a no-difference control.
No per-person outputs leave the cluster.

Expect R higher, with weaker transfer than its predicted part. The opposite or unresolved
is plausible. Shared acquisition, motion and anatomy can all transfer. The two training
pipelines differ, so this test cannot attribute a result to the loss alone.

## Built 21 Dec 2026, local checks only

Eight tests pass, including planted cross-scan and scan-specific signals, reversed
roles, equality, removing acquisition effects, principal components fitted only on
training people, a mismatched split, the 661-feature inventory and privacy failures.
The bootstrap agrees with physically repeating sampled rows to numerical precision.

The first local environment (HCD_env) warned during matrix multiplication despite
finite results. Both suites passed again in adni-analysis with RuntimeWarnings
treated as errors. No ADNI data read or jobs submitted. The shared launcher and
input code are in stage291. It checks the cluster copies used for stage 287,
including that job's version of score287.py before its figure edits.

From the repository root, the offline check is

```bash
PY=/opt/miniconda3/envs/adni-analysis/bin/python bash out/burden_feasibility_20261102/causal/stage291/run.sh 291 check
```

On the research PC, after approval, submit one CPU job. The launcher uses the
PC's monai_env by default. Once the job succeeds, collect its aggregate report.

```bash
bash out/burden_feasibility_20261102/causal/stage291/run.sh 291 submit
bash out/burden_feasibility_20261102/causal/stage291/run.sh 291 collect
```

The collector checks DONE, the digest, feature count and absence of subject IDs.
Only score.json comes back to causal/stage291. The report includes the verdict,
scores, uncertainty and individual feature summaries. No subject-level arrays,
fitted models or logs come back. The two jobs are independent.

A full-size offline smoke test used six synthetic exports of 1,552 rows, two
views and 512 units with stand-in label and acquisition tables. The shared loader,
all of stage 291 including 1,000 resamples, and aggregate writer passed on 661
features. Independent noise gave unresolved. No real subjects were used.

21 Dec 12:53. Mac draft 290 assigned PC stage 291 before deployment because PC stage 290 was taken. No rule or random seed changed. Both submissions authorised.

## Results, 21 Dec 12:56

Submitted burden-s291 at about 12:54 after all eight PC tests passed. The job finished
and the aggregate checks passed. Rule X gives **similar**. On 431 new people the
distinctive part predicted across seeds in the same scan at R² .204 for contrastive
and .341 for reconstruction. Switching scan gave .017 and .032. The difference
(contrastive minus reconstruction) was −.0148, paired 95% interval [−.0269, −.0021].
The entire interval lies inside ±.03, slightly favouring reconstruction. All three
pairings were negative (−.0183, −.0144, −.0117). Acquisition adjustment for the
first pairing gave −.0134. Neither distinctive part reached .05 cross-scan R².

Descriptive, same reader on the whole leading 20 components, cross-scan R² .681
versus .499. The expected advantage for the contrastive residual did not appear.
These are linear predictions between blocks. Low transfer cannot rule out shared
anatomy that this reader cannot recover. See score.json for the aggregate report.
