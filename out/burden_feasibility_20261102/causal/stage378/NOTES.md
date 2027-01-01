# Stage 378. Shared information left after prediction from one model

Rules written 27 Dec 2026 before new residuals or warnings. Existing outcomes are known, so this is a retrospective comparison with a fixed rule. All inputs are local. No encoder training or new people.

## Comparison

- Primary sample is the same 100 eight-unit models on the original fixed-position synthetic bank from stage 373. Use its frozen nonlinear recovery decisions and its relative-volume warning (below 10%). There are 67 incomplete and 33 complete. The volume rule caught 25 and flagged one complete model. The five higher-temperature runs all missed burden and sulcal variation in both views. Other groups with no passes need not share the same omission. All comparisons pair the same models. Use only one model's outputs plus its paired scans to score it.
- Additional challenge from the new review. Stage 302's 20 whole-scan models (W and Wr, ten each) missed the same faint spot and held each of seven other factors. Stage 351's H11 held all eight, ten models. Same architecture and width, different banks. Report separately from the 100. Verify the actual per-view scores for the spot. Compare a scan-based detector to stage 373 volume extended unchanged to width 11 (ten tangent directions) on these models. Never use a spot mask or location, labels, or another encoder to choose variables, directions or thresholds. These groups cannot isolate the effect of dimming because the spot generation also differs.
- Verify model and archive identities, scan order and splits. Test inputs are the 1,000 held-out people. Use all 2,000 existing training people to fit predictors and choose directions. A residual procedure uses more paired images than the volume derivative, which samples 128 of those 1,000 test people. This compares the existing procedures, not equal computational costs. Also report the residual result restricted to those 128. The original 100 use stored outputs from the same checkpoints. Check both views against the prior replay within .001 SD or require the precision-matched archive to agree and document it. For stage 302/351, verify the saved test outputs from the checkpoint within .001 SD at matching settings. Freeze decisions and score file hashes before joining labels or judging.

## Primary diagnostic

1. Predict **both scans from the same code**. Repeat once using the T1 code as input and once using the FLAIR code. Represent each whole scan by its leading 64 principal component scores, fitted on standardized training scans. Standardize each scan within its nonzero mask and retain all spatial locations (background zero). Use one generic calculation across every factor. This tests large patterns of voxel variation. A faint feature may be absent from this representation.
2. Regress the paired scan features on the code, linear least squares with intercept then Gaussian kernel ridge on the errors (width parameter .5 divided by code width, penalty .01, fixed from the range used by the project's previous detector). Standardize from training data. Use five folds on training people to obtain predictions for people excluded from each fit. Predict the test people with the full training fit.
3. From the two training error matrices, learn the two linear combinations with strongest remaining agreement by regularized canonical correlation analysis (CCA, ridge .1 of mean variance on each side, as in stage 75). Freeze those directions. Measure their correlation on held-out people. A model's score is the larger of the two held-out correlations from step 1. **Flag above .50** as a practical substantial correlation cutoff, not a statistical test of independence. .50 is the project's conventional shared-direction threshold. Also show .40 and .60. Check shuffled test pairing and repeat on half samples. Failure to fit a shared nonlinearity can mimic missing information.
4. Primary comparison is balanced accuracy (mean of fraction of incomplete models flagged and fraction of complete models cleared), plus ranking by AUROC (fraction of incomplete–complete pairs correctly ordered, half credit for ties). Call the scan method better overall if balanced accuracy improves by at least .05 and its AUROC beats relative volume. Call it useful as a standalone detector only with at least 80% sensitivity and 80% specificity and at least 80% caught in each shared-miss group with at most 20% false alarms in H11. Show the same comparison at volume's false alarm count as a descriptive ranking check, never as an operational threshold. Show accuracy in families with both outcomes, and within-method pair rankings, as pooled results can reflect training method.
5. Include an explicit toy where the same factor is always dropped, or replaced by unrelated noise. Check intact codes and invertible nonlinear recodings. Check a shuffled pairing. A paired-scan residual should in principle reveal a missing factor that both input features still show, even with replacement. These controls have no effect on the threshold.

## Secondary comparisons, fixed now

- Repeat on the first 100 models with their own 64 spatially averaged backbone features, under the same code for both scans. Also check the earlier stage 75 design predicting each view's features from its own code instead, keeping the same fixed kernel settings for the comparison. This differs from the original grid search. The two sufficiency-penalty arms trained against a related quantity. Report separately. On the extra models use the last convolutional layer's spatial mean for this descriptive comparison.
- For the image diagnostic, also measure the size of the shared error relative to the original scan variation. Whiten the training features with ridge .1, take the leading singular directions of the error cross-covariance in those units, and measure held-out residual covariance divided by the original standard deviations along the selected directions. Apply .50 to this secondary score as well. This tries to avoid calls from strongly correlated but tiny residuals. No picking the best method after seeing the answers.
- Expectation. Residuals should pick up missing factors when both scans still show them. I expect the backbone to separate more misses than volume in the original groups, and the direct scan test to struggle with nonlinear reconstruction and faint, localized factors. No real-data or universal completeness claim.

## Additional check before the residual score run

An alert on a model known to miss the spot does not establish that the alert came from the spot. After freezing the scores, read each factor from the 64 image patterns alone by linear ridge (standardize and fit inside five held-out folds, unit ridge penalty, seed 378) on the 1,000 test people. Also measure the squared correlation between the leading held-out residual signals and each factor's own part for the five high-temperature runs and each additional spot model. Use the tested conditioning view with the higher held-out score. Report both scan signals. These are diagnostics only. Do not use them to tune the scorer.

## Results on 27 Dec 2026

**The shared scan errors failed as a single-model warning.** The only promising use was ranking runs of the same training method by errors in their internal features. That variant missed the faint spot in every run. No method passed the criteria above.

A code is the list of numbers the model gives a scan. T1 and FLAIR are the two scan types. A residual is what remains after subtracting a prediction. A seed is a different random start for training. Each score used one saved model and its paired scans. The score had no access to the factor values, to other models or to the recovery decision. The outcomes of these earlier experiments were known when designing the comparison.

We used the earlier nonlinear recovery test to grade models separately. It tries to read the part of each simulated factor left after accounting for its causes. **Clarification on 27 Dec in stage 379.** The earlier description of a pass as .40 explained variance for each factor alone was incomplete. The original 100 were graded on the worst recovered linear combination of those parts and on the ventricle–burden plane in both scans. Named omissions use individual factors. For the additional 30 the archived decisions agree with the .40 per-factor rule. No decisions or counts changed. “Complete” below means passed the recovery test. A failed read alone cannot establish loss of all information.

### Original 100 models

The volume rule warns when the model's sensitivity is so uneven across directions that it preserves less than 10% of the volume possible at the same total sensitivity. The scan rule warns when held-out correlation of the two errors exceeds .50.

| Method | Incomplete flagged /67 | Complete flagged /33 | Balanced accuracy | Fraction of all pairs ranked correctly | Correctly ranked within method /120 | Most caught with ≤1 false alarm |
|---|---:|---:|---:|---:|---:|---:|
| Relative volume | 25 | 1 | .671 | .642 | 75 | 31 |
| **Scan errors, one code predicts both scans** | **67** | **33** | **.500** | **.378** | **50** | **1** |
| Scan errors scaled by original variation | 67 | 33 | .500 | .601 | 58 | 21 |
| Internal features, one code predicts both | 66 | 33 | .493 | .705 | 88 | 33 |
| Internal features, each scan's own code | 44 | 9 | .692 | .698 | 114 | 17 |

Balanced accuracy gives equal weight to catching incomplete models and clearing complete ones. Each of the 2,211 pairs has one of each. The last column uses the labels to find the best possible threshold on this sample at volume's false alarm count. It is descriptive only. The fixed volume cutoff caught 25. Even the best improvement in balanced accuracy was .021, below the required .05.

- **Matching people mattered.** Scan scores were .962–.978. Shuffling one scan across test people gave −.044 to .044 and zero flags. The real pairing test still flagged everyone at .40 or .60, from either scan's code alone, on either half of the test people and on the 128 people used for volume. Scaling by the original variation did not rescue it.
- **Ranking is easier than a standalone alarm.** Seven training groups contained both outcomes. They contributed 55 models and 120 overlapping pairs. With each scan's own code we caught 20/22 failures and flagged 9/33 passes in these groups. Volume caught 8/22 and flagged 1/33. Restricting pairs to the same hardware after the fact gave 90/96 correct versus 63/96 for volume. Pairs share models and people. They are not independent replications.
- **How the model was trained matters.** Each scan's own code gave only 1/20 warnings in the two groups trained with a penalty against related leftover signal. All 20 failed recovery. This variant uses two outputs from one model. It differs from conditioning both scans on the same code and is an adaptation of the earlier stage 75 test, with fixed prediction settings.
- **A shared failure can give an uninformative success.** All five high-temperature runs missed burden and sulcal variation in both scans. Every method flagged 5/5. The leading scan errors had at most .0026 and .0041 squared correlation with the two respective missing parts. An alarm here is weak evidence about what triggered it.

### Same missing factor across all random starts

The two groups W and Wr from [stage 302](../stage302/NOTES.md) used different ways to form training batches. All 20 runs failed on the faint planted spot in both scans (R² −.119 to −.075) and passed the other seven factors. All ten H11 models from [stage 351](../stage351/NOTES.md) recovered all eight, including a stronger spot (R² .785 to .836).

| Method | W caught /10 | Wr caught /10 | Total caught /20 | H11 false alarms /10 |
|---|---:|---:|---:|---:|
| Relative volume | 10 | 5 | 15 | 10 |
| Scan errors | 10 | 10 | 20 | 10 |
| Scaled scan errors | 10 | 10 | 20 | 10 |
| Internal features, one code predicts both | 0 | 10 | 10 | 6 |
| Internal features, each scan's own code | 0 | 0 | 0 | 0 |

Same architecture and width, different image banks. The generation of the spot changed in more than strength. This checks whether a rule travels to a hard problem. It cannot estimate the effect of dimming alone. At width 11 the volume calculation includes ten directions for eight factors. Spare directions can have low sensitivity in a complete code.

### Why the warning fails

1. **The predictor can miss something that the code kept.** In the small [controls](controls.json), the scan method flagged 10/10 deletions and 10/10 replacements with unrelated noise. Intact codes gave 0/10. Changing coordinates with an exactly reversible nonlinear bend gave **10/10 false alarms**. All absolute shuffled scan scores were below .068.
2. **The same problem occurs on the original scans.** After grading, we replaced the code with the seven true simulated content values in a separate [control](oracle.json). Both predictions used all seven together. Held-out correlation was **.97384**, inside the range for the trained models. No factor was omitted from this input. Approximation errors shared by both predictors or shared image detail beyond the recorded factors can generate a warning. This control does not distinguish the two.
3. **The chosen image features can also miss the signal.** The 64 whole-scan patterns accounted for about 93% of training image variance. After scoring, a five-fold linear read from those patterns gave R² −.098 / −.083 for the faint spot and .735 / .774 for the stronger one (T1 / FLAIR). Negative means worse than the mean baseline. The largest squared correlation with the faint spot across all 40 chosen scan error signals was .0025. These [checks](visibility.json) establish weak linear sensitivity here. They leave open nonlinear information or information outside the 64 patterns.

The test measures one kind of remaining association after approximate prediction. The [population argument](../../../../paper/completeness-test.md) concerns the full conditional distributions under assumptions about the scans. These are different claims. Neither a high score nor a low one certifies completeness.

### Verification and reproduction

- [Original rules](rules.md) and [additional check](check_plan.md) preceded scoring. [Model scores before grading](scores_before_join.csv) were frozen with SHA-256 `b4cd6a645c24c874fba19a5c18b6f8e1dc56d2236703cf7e5b3c45ba53d9bfb8`. [Manifest](manifest.json), [joined table](by_model.csv), [group counts](results.json), [plot](comparison.png) and [updated review](REVIEW.md).
- All 130 test codes matched their archives exactly at the archived precision. For recipe seed 12, comparing different convolution settings gave discrepancies of .00162 / .00149 training / test standard deviations. Replaying each setting matched its own archive exactly. See [precision check](precision.json) and [prior test replay](../stage373/replay.json).
- Independent recounts from the saved projections checked the 130 scores, decision counts and pair rankings. A separate CPU fit of both directions for plain seed 6 matched within 1.2 × 10⁻¹⁴. The scoring procedure was unchanged. An initial launcher import referred to the older volume script, whose outputs were cached. The launcher now checks which scorer it imports.
- Run from this folder in the local `monai_env` environment with the saved banks, model files and earlier stage outputs present. Extraction and scan decomposition use the local GPU. Intermediate features and projections are cached and checked against the source files. No encoder weights change.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B extract.py
python -B images.py
python -B check_replay.py
python -B run_all.py
python -B judge.py
python -B trace.py
python -B oracle_check.py
python -B audit.py
python -B plot.py
```
