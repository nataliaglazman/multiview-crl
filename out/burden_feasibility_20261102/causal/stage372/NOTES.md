# Stage 372. Can local volume expansion flag incomplete synthetic codes?

Rules written 27 Dec 2026 before computing any expansion on these runs. The request was to test volume expansion on existing synthetic models without knowing the true factors. Local inference only. No new subjects or training.

## What is already known

The original eight-output recipe on the fixed-position bank has 9 passes among the 15 locally saved runs (5 on this PC, 10 A100). Stage 116 has 7 of 10 passes each for the learned metric (AnInfoNCE) and Euclidean alternatives. The seed outcomes are already known historically. This is a new score on existing experiments, not a blind prospective replication. Stage 74's three additional checkpoints are not local and have colliding names. Exclude those, not their local counterparts.

## Primary test

1. Use every local recipe seed (42, 2–5, 6–15), at 20,000 steps. The scoring program must use only images, fixed preprocessing and checkpoint weights. No true factors, recovery scores, styles, or trained predictors of them. Keep the existing two image types and apply exactly the same computation to each. Use the first 512 training images to fix per-output mean and standard deviation for each view and model. Use the same 1,000 test people for all models.
2. Use the direction of the eight standardized outputs (divide by length), since the cosine loss sees the direction. Differentiate it with respect to the original nonzero scan voxels, allowing the second, residual input to change according to its actual standardization and training principal component subtraction. Hold masks and training statistics fixed, differentiate before rounding to float16, and evaluate the model at the saved inputs. This measures sensitivity to voxel changes. It cannot isolate the unknown directions that correspond to anatomical changes.
3. For each scan take the sum of the base-two logarithms of the seven tangent singular values. These are the seven local stretch factors after projecting away the radial direction. Average over people and the two views, weighting each equally. Smaller is predicted to be better. Do not choose the sign after looking. Scores are comparable within a training method, not absolute counts of bits lost. Write all scores before joining outcomes in a separate program.
4. Use the frozen nonlinear recovery tests from stage 347 (m8 only) and stage 116. A complete run meets .40 in both tests of both views. Verify checkpoint step, distinct files, and replay the reference output embeddings before interpreting. A replay discrepancy above .001 root mean square in units of each output's standard deviation, a non-finite score, or a deficient required rank stops interpretation until resolved. Check derivative algebra against a known map and a direct calculation.
5. Primary statistic is AUC, the fraction of complete/incomplete pairs where the complete model scores lower (half credit for ties). Report the exact one-sided probability under random assignment of pass labels with the same count. The units of inference are models. Repeat within training hardware and report an exact permutation test stratified by hardware. Call it useful here if pooled AUC >= .80 with one-sided p <= .05 and within-hardware AUC >= .75, weak if pooled AUC <= .60, otherwise uncertain. AUC below .5 goes the wrong way. Do not fit a cutoff.

## Checks beside the primary answer

- Repeat unchanged on the 10 AnInfoNCE and 10 Euclidean runs (seeds 6–15). These use the same people. The second loss uses unnormalized lengths, so the spherical score here tests portability. Call the primary finding transferable only if it is useful in the original recipe and both additional AUCs reach .75.
- Show the two views separately, the two halves of the people, subject resampling stability, and the success rate of picking the lowest score among triples containing a pass. Compare to the random chance of that pick and to picking by high mean paired cosine alone.
- Diagnostic only. Report the eight-dimensional standardized code without unit normalization, treating the two input channels as independent, and volume under changes shaped like training scans (project the derivative onto the 512 centered training images, divided by the square root of 511). Also show a correction subtracting a nearest-neighbor estimate of output entropy on the sphere (7 times mean log2 fifth-neighbor chord distance up to a common constant). No picking a winning measure as the primary one.
- My prior is weak or uncertain discrimination. A missing direction may collapse, reducing volume, while noise sensitivity may raise it. These encoders neither agree exactly nor have a guaranteed uniform output law. No claim about exact invertibility or real MRI from this test.

## Replay check added during scoring, before joining outcomes

An interim image-only replay check found 0.00149 output standard deviations for one unit in recipe seed 12. The saved export used the two-view path with batch size 32 and the default convolution precision. The gradient pass uses full single precision and batches of 16. For every discrepancy over .001, keep the original score and run both precision settings through the original export code on the same checkpoint. Require the original setting to reproduce the archive within .001 and the full-precision setting to reproduce the scoring outputs within .001. Record all discrepancies. After freezing all scores, also rerun the original nonlinear recovery test on the full-precision outputs for each exception and require the same pass/fail decision. Stop if any check fails. No change to the ranking rule or population.

## Existing practical benchmark added before joining outcomes

Stage 84 already saved the pairwise prediction scores for exactly our two original hardware groups. For context compare its published rule to low volume on identical within-hardware pairs and triples, using the same nonlinear outcomes here. Read only the cached pairwise prediction scores for selection. Rank each model by its worst prediction of another model's shared outputs in the group, higher best. For triples compute the minimum against just those other two, and include triples containing at least one pass. Give random tie credit. These are descriptive comparisons. The earlier analysis used different recovery labels. The method needs other models and additional training images.

## Reproducing the check

Run from this directory in `monai_env`. Inference and replay use the local GPU. The score files are small and one per checkpoint. The main script skips completed scores if both the code and model file hashes match. Use a clean output directory for a different batch size.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -B test_stage372.py -v
python -B volume.py --device cuda --batch 16
python -B check_gradient.py
python -B replay.py
python -B judge.py
python -B recount.py
python -B compare.py
```

`volume.py` produces the per-scan measurements. `replay.py` checks archived outputs without opening factors. `judge.py` writes score means and hashes to `scores_before_join.csv` and `manifest.json` before opening recovery outcomes. `by_run.csv` and `result.json` include outcomes. `recount.py` checks a second set of saved recovery records for the original runs, recomputes means, counts the pairs directly and enumerates all permissible assignments for the primary test. `compare.py` uses the saved stage 84 scores with the new outcomes. All selections use the same code for all factors.

## Follow-up rule fixed 14:19 GMT after the first 35 scores, before any additional volume scores

The predeclared low-volume rule failed (9/54, 0/21, 7/21). Keep that result. Test the opposite rule on three further groups from the same bank. These are the remaining five-seed, 20,000-step, direct eight-unit recipe variants without a projection head or continuation in the original PC panel (stage 75). Use e100, harm and tau1, each with seeds 42 and 2–5. Their historical linear results are known, with zero linear passes for tau1. These models reuse seeds and scans, so this is a test on additional models, not an independent dataset.

- Keep every setting of the primary measurement, including all 1,000 people, both views, replay checks and the frozen volume program. Use **higher** mean volume for selection, fixed before looking. Freeze scores before computing each new nonlinear stage 96 label. Use the same criterion as above. Rerun any numerical exception on the full precision outputs too.
- Count all complete against incomplete pairs within each training method, skipping groups with no contrast. Report the fraction correctly ordered, one-sided exact p conditional on pass count per method, and a sensitivity test permuting the five seed identities in unison (120 possibilities). Call the new direction supported here if it wins >= .75 overall, p <= .05 under both tests, with at least two mixed groups and a majority in each mixed group. Call it weak at <= .60, otherwise uncertain. I expect higher to help, with substantial uncertainty due to small groups. No absolute cutoff. Also compare with the existing stage 84 score on the same models, and describe the effect on three-model selection, including for the first 35 (exploratory there).

## First 35 models

**The proposed low-volume rule failed.** A code counts as complete here when a flexible predictor can recover every tested direction of the seven synthetic factors well enough from each scan type. We used the project's threshold of .40 for the weakest explained variance (R²) across four tests. This is an operational label. It cannot prove exact mathematical invertibility.

| Training | Complete | Lower in complete | Higher in complete | Two-sided exact p |
|---|---:|---:|---:|---:|
| Original | 9/15 | 9/54 | 45/54 | .036 |
| Learned metric | 7/10 | 0/21 | 21/21 | .017 |
| Euclidean loss | 7/10 | 7/21 | 14/21 | .517 |

- Each comparison puts one complete and one incomplete model trained the same way side by side. The original one-sided p for **lower** is .987. We had set .80 as the useful fraction, with .50 expected by chance. Among original models trained on the same hardware lower wins 5/30 (.167, two-sided p .054). Sign reversal here is exploratory. These tests use the same bank. Pair counts share models. The exact tests shuffle model labels, never pairs or individual scans.
- T1 / FLAIR separately give 8/54 and 8/54 for lower on the original models. Each half of the people gives 9/54. Across 1,000 resamples of the people the central 95% range is .167–.185. Resampling the nine complete and six incomplete models gives .000–.444. Model count is the main limitation. A resampling range of zero width at perfect separation in the learned-metric group does not mean certainty on new models.
- On the original models the means are −16.22 for complete and −17.91 for incomplete. The difference, 1.69 log₂ units, corresponds to a factor of about 3.2 between geometric mean local volumes. Absolute levels depend on image units. The lowest four scores all belong to incomplete codes, yet seeds 8 and 9 are incomplete and score above some complete ones. There is no clean cutoff.
- On those 54 comparisons, lower still loses after allowing eight unnormalized outputs (9), perturbing both channels independently (8), using training scan covariance (7) or subtracting estimated output entropy (12). Higher mean agreement across the two scans wins 20. Details are in `summary.txt`, `by_run.csv` and `result.json`.
- Take all triples of original models on the same hardware containing both types. Of 105 such triples, lower picks a pass in 23, random choice expects 57, higher picks a pass in 88 and the pre-existing cross-seed prediction rule in 105. It asks which model best predicts what the other two models share between scans. On the entire panels its score also ranks all 30 pairs correctly. These 105 overlapping triples reuse just 15 models. The 21 all-pass triples add a win to every method. Reversing the volume rule on mixed triples without grouping hardware gives 294/351, 84/84, 69/84 across the three methods. See `compare.json` and `high_triples.json`.
- Checkpoint verification found exactly one exception. For original seed 12, the mismatch of .001492 standard deviations fell to zero using the exporter's default convolution precision. Full precision repeated the scoring run exactly at batch size 16, within .00000026 at 32. Recomputing recovery gave .61840 against the archived .61849, both complete. No model was dropped. The score table fingerprint before and after joining outcomes is `4a6f6ae5643d1ff6c24e07452e6e08401e9a4b37a0dd4a49deb6f9aa238a30df`. The independent CPU derivative check for original seed 42, first person, differed by less than .000003 in either scan.

### How to read the sign

The clock example keeps full local dimension and wraps the same output around twice. That can raise the average log stretch. These trained encoders can instead ignore variation. Flatten one side of a box and its volume shrinks. This is a possible explanation for the observed direction. The measurement alone cannot identify which mechanism is present. It measures local responses to image changes, including sensitivity to noise, while the theoretical calculation uses changes in the shared factors and fixes the output distribution. A volume penalty could reward a collapsed direction. No inference about real MRI or a universal threshold follows.

### Follow-up commands

Run `python -B follow.py --device cuda --batch 16`, `python -B follow.py replay` and `python -B follow_judge.py` in sequence. Then rerun `recount.py`, `compare.py` and `plot.py` (the combined figure uses both experiments). The extra measurements, recovery tests and outcomes are in `more/`.

## Follow-up result, 14:26 GMT

**Promising, still uncertain by the rule above.** The higher-volume model was complete in 11/12 within-method comparisons. Refreshing the batch neighbors every 100 steps gave 3/5 complete, 6/6 pairs correct. The nonlinear redundancy penalty gave 2/5 complete, 5/6 pairs correct. At the higher contrastive temperature all five failed, so there was no complete model to rank in that group. All replays were within .000958 standard deviations. The score table was frozen with fingerprint `ad66670e5d102784310c10b3964c7b0de2487e15c6f1b87af6a587bd6bc36e33`.

Shuffling pass labels independently within each method gives 3/100 equally good or better assignments. Moving the same random seed together across methods gives 12/120, or p = .10. That misses the .05 requirement. Only ten models supplied informative comparisons, drawn from the same five seed numbers. Direct enumeration in `recount.py` repeated both tests.

Among the 18 overlapping mixed triples in the new groups, high volume picked a complete model 16 times, low volume once and the existing prediction rule 18 times. Random choice would average nine. See `more/compare.json`. Across the original and follow-up panels, these are 104/123 for high volume, 24/123 for low volume and 123/123 for prediction. This comparison excludes the initial learned-metric and Euclidean groups. ~~Their cached prediction panels were unavailable.~~

**Correction, 27 Dec 14:30 GMT.** I missed the learned-metric predictions stored separately in `../stage100/panel.json`. All ten run names in that stage's `detect.json` match `replay.json`. Applying the same rule to the saved `an8_s6` through `an8_s15` pair scores with the nonlinear labels in `by_run.csv` gives 18/21 correct pairs for cross-seed prediction and 21/21 for higher volume. Recomputing each candidate's minimum against just the other two models in each mixed triple gives 76/84 for prediction and 84/84 for higher volume, with no ties. This is a descriptive check on ten reused models. The 123/123 result applies only to the original and follow-up panels. I found no corresponding saved Euclidean panel.

**Practical decision.** Retain the existing prediction rule when several models are available. Within a fixed training setup, unusually small volume is worth checking as a warning of missing variation. A high score alone cannot establish completeness. Do not train to minimize or maximize this quantity on this evidence. A stronger check would commit to the higher-volume rule and test on new seeds and a different image bank.
