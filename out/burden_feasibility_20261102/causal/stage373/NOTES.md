# Stage 373. Can one model warn us that every seed missed the same factor?

## Rules fixed on 27 Dec 2026 before the new measurements

No training, no new people. All scores and warnings are calculated for one encoder at a time. Training and test scans from its own image bank are available. The rule must use no factor values, factor count, other encoder, training-method label, or recovery decisions. The volume of an image derivative has units. Rescaling all input intensities can move the old raw score by an arbitrary amount without changing information. Stage 372 reported ranks, so simply reusing a cutoff seen there would not answer the question.

### Primary test

- Measure how much of the largest possible volume survives given this model's own total sensitivity. Use the stage 372 derivative of the direction of the standardized code through both input channels. For a code of width m there are d = m−1 tangent directions, taken from the model output shape. For their stretch factors s, compute
  `fraction = product(s) / (mean(s²)^(d/2))`. At fixed sum of squared stretches an equal stretch in every direction maximizes the product. This relative volume is 1 for equal stretches and 0 if a direction vanishes. Uniform changes in sensitivity cancel. Unequal stretches can come from normal anatomy or image noise. There is no theorem giving a cutoff.
- Flag a model if the geometric mean fraction is below **0.10**, i.e. more than 90% of this volume is lost. This is a proposed convention fixed without fitting. Average logs over both scans and people as in stage 372. Fix 512 training scans for standardization and 128 evenly spaced test people from the 1,000 to limit derivative cost. Show half-sample and view stability, the .05 and .20 cutoffs, and raw log volume descriptively.
- Test untouched volume scores on the ten plain cosine and ten plain Euclidean encoders, seeds 6–15 (stages 110, 111). Both families are known from stage 116 to be incomplete in every run. Whether the same named factor is weak for all is a separate question. Include ten projection-head runs, five PC and five A100, seeds 42, 2–5 (stages 71, 71a), for mixed controls whose volume scores are also new. Measure the exported codes before the training head. Also run the exact same test on stage 372's 50 models for positive and negative controls. Previously known raw volumes and outcomes make these retrospective. No screening by volume or by which factor was missed.
- Freeze measurements and single-model decisions first. Check all raw replays against their own archive, same 20,000-step checkpoint, same people. Use stage 372's .001 output SD discrepancy rule with its precision check for exceptions. Compare the original log-volume against stage 372 for its 50 remeasured models. Require agreement within .05 on the mean and no excess above .05 on more than 1% of individual scan scores. Verify the formula on analytic examples. Resolve failures before interpretation.
- Only then grade on the 1,000 held-out people using the existing stage 96 nonlinear readout and .40 rule. Compute each factor's own-part R² from the same out-of-fold predictions, holding each run to the same rule in both scans. An own part is the variation of a factor left over after accounting for its causes. Require the same named own part below .40 for **both** views of **every** seed in the family to call this a shared omission. Also report below .10 as severe, and below .40 in at least one view separately. Check every factor equally. Low recoverability is evidence of a miss by this test, not proof of zero information. A weak linear combination alone does not count as the same named omission.
- Primary target groups are plain cosine and plain Euclidean separately. Also report the five high-temperature seeds from stage 372 by the same definition. A useful warning must flag at least 80% of each qualifying new family, clear at least 80% of complete models and flag at least 80% of incomplete models in the mixed families pooled. If neither primary group qualifies, no natural shared-omission verdict. Report new and previously seen controls separately. Give a complete confusion table and sample counts. No claim that another seed or a shared scan supplies independent replication.

### Diagnostics fixed before results

- Compare to the volume from directions with the observed training-scan covariance divided by the corresponding volume of the model's own standardized outputs projected onto that same tangent plane. A linear code gives a ratio near one for matched covariances. Use the same .10 cutoff and a fixed regularizer of one millionth of the mean output variance for numerical stability. Also show the .10 shape rule under those training directions. Never change the primary choice based on performance.
- Label-free comparator. For each model, use the paired codes to find how many independent linear combinations are correlated at least .5 across views on held-out people. Learn the paired directions on 512 training people. Flag fewer than width minus one. This is a check for shared variation, not a volume score. No other encoder enters it.
- Positive and negative controls with known answers. Rotate an intact representation by ten seeds, drop the same coordinate in all ten, or replace that coordinate with independent private noise of the same distribution. Use identical scoring. The last case tests whether a full local volume can hide a true omission.
- Expectation. Clear loss of rank should be easy. Real failures may replace the missing direction with noise or a nonlinear copy. I expect some misses and no universal guarantee. Any further analysis is exploratory.

## Supplemental test fixed after the first 80 decisions and before measuring the next 20

The primary arms both failed in all ten models but neither had a single named factor below .40 in both views for every seed. The five secondary high-temperature runs did. At 14:44 GMT extend the test to the twenty stage 77 checkpoints with different seed numbers (16–25), ten using the additional sufficiency penalty in the recipe, ten using it in the lean training setup. All failed earlier linear tests. I do not yet know whether their nonlinear readouts show a common named omission. Use the same scoring, replay and grading rules as above and keep the original results separate. Freeze their warnings before grading. Report both arms regardless of qualification. Do not rescue the original verdict with these additional tests. I expect the normalized warning to miss some or all failures. As an additional descriptive check, report the raw volume ranges of the original groups because normalization changes the score. No fitted cutoff.

## First 80 results

**A low relative volume caught an extreme common failure and missed most incomplete codes.** The two intended new groups did not meet the shared-omission definition. All 20 plain models were incomplete, yet no single named factor was below .40 in both views for all ten seeds of either group. The independent part of burden was weak in both scans in 5/10 and 6/10 respectively. A model can fail on a combination of factors even if each is readable separately.

The secondary high-temperature group did qualify. All five runs missed both burden and the sulcal factor's own variation. Over the ten model/view combinations, the best R² for burden was .035 and for the sulcal factor was .221. Each individual code raised the warning. Their relative volumes were .0055% to .0265%. Stage 372 already showed their extreme raw volumes. All use the same data and training method. This is a positive example, not a fresh confirmation on five different datasets.

| Models | Incomplete flagged | Complete flagged in error |
|---|---:|---:|
| Plain cosine | 0/10 | — |
| Plain Euclidean | 0/10 | — |
| Higher temperature | 5/5 | — |
| Seven methods with both outcomes | 8/22 | 1/33 |
| All initial models | 13/47 | 1/33 |

- Among 30 previously unmeasured models including the projection heads, it caught 1/25 with 0/5 false alarms. Among 50 previously measured, 12/22 and 1/28. Using just the first half of the scans gave 13/47 and 1/33, the other half 12/47 and 1/33. Each model used exactly the same rule. Models, not subjects or comparisons, are the unit of these counts.
- With the stricter .05 threshold it caught 9/47 and falsely flagged 0/33. At .20 it caught 17/47 and falsely flagged 12/33. Using the training-scan covariance to weight directions flagged all 80. Dividing that volume by that of the code cloud caught 30/47 with 21/33 false alarms. Counting correlated directions flagged none. None met the mixed-family target.
- The old unnormalized log volume is also revealing. All 20 incomplete plain models scored higher (−9.01 to −7.85) than all 33 complete models (−21.82 to −12.15), while all five high-temperature failures scored lower (−33.35 to −29.21). Even in this single bank, selecting one side of an absolute raw-volume threshold cannot catch both extremes without also flagging every complete model.
- The range of raw volume across training methods makes the earlier within-method ranking result consistent with this failure. Changing every stretch by the same multiplier changes raw volume by its seventh power. The normalized rule cancels that multiplier at the cost of losing information about absolute sensitivity.

### Controlled omissions

The toy uses independent standard Gaussian factors x and a quadratic feature (squared radius minus its mean, divided by its standard deviation). A rotation produces a different code per seed. We normalize the code to unit length and take exact derivatives. The radius is recoverable from the last feature relative to the first coordinates before rotation, since the function r minus a positive constant divided by r is strictly increasing. Dropping one factor gives at most six tangent directions and flagged 10/10. Intact controls flagged 0/10. Replacing the same factor with independent, scan-specific noise flagged 0/10 despite the exact loss of that factor. Swapping the input columns preserves the singular values after the corresponding swap of the input point, verified to within 2e−15 on log fraction. The one-scan distributions of the volume scores are identical. Pairing the views could help a different test that asks which changes are shared. The volume alone cannot know what a direction represents.

### Verification

The first 80 decisions were frozen in `decisions.csv` before recovery grading. Their SHA-256 is `9e334c3663a44e928f4308182c8e238db50fc33746f19e43717019f140ee4431`. All 50 earlier models repeated the stage 372 volume on the 128 sampled people within .010 at every scan, mean absolute difference below .00064 for every model. The sole precision exception, original seed 12, returned identical stored outputs to the earlier verified full-precision replay and kept its passing label. New nonlinear readouts agreed with the existing references for all 25 target models. `audit.py` independently recomputed each volume from the product of the stretches and rechecked single-file decisions, factor counts and outcome tables.

### Reproduction

Run from `causal/stage373` in `monai_env` with the trained checkpoints, synthetic image bank and archived reference outputs locally available. The two measurement programs run on the local GPU. The first CPU grading run and the later supplemental grading use cached results on repeat only after checking the inputs and the readout program.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=5
python -B test_stage373.py -v
python -B controls.py
python -B measure.py
python -B score.py
python -B grade.py
python -B report.py
python -B extra_runs.py
python -B extra.py
python -B audit.py
python -B plot.py
```

To verify a single decision without reading any other model or outcome, run e.g. `python -B score.py blind/plain_6.npz`. The score file holds only the model's measurements, scan codes and checksums. The input list in `roster.py` schedules the analysis. The function `score_one` takes no run name or reference data from other models. Only the training codes, sampled outputs and measured derivative spectra from the selected checkpoint enter. The primary warning uses just the seven measured tangent stretches per scan. `rules.md` is the frozen copy of the initial plan. `decisions.csv` and `extra_decisions.csv` precede the corresponding evaluations in `by_model.csv` and `extra_by_model.csv`. The first per-factor file covers the 35 models re-evaluated from scratch, and the second covers all 20 supplemental models. For the other 45 we reuse stage 372's recovery results.

## Supplemental result and practical decision

Both additional stage 77 groups failed recovery in all ten runs. Neither group qualified for the common named omission test. For both, the ventricle's own part was weak in both scans in seven of ten runs. The sulcal factor was weak in two of ten in the first and eight of ten in the lean group. The warning caught 3/10 and 9/10 respectively. The largest replay discrepancy was .000735 standard deviations. `extra_decisions.csv` was frozen with SHA-256 `3084ed10c51027e301941ff1db67a1ee25719cdbea54d1670b7ca8dd933c22a0`. The job resumed from its saved files after an interruption at model two with identical program and checkpoint hashes.

Across all 100 saved models the warning caught **25/67** incomplete models and falsely flagged **1/33** complete models. At 5% it caught 19/67 and flagged 0/33 complete models. At 20% it caught 35/67 and flagged 12/33 complete models. These rates describe a deliberately failure-heavy collection of checkpoints on the same subjects. They do not estimate prevalence or real-world predictive values.

Use a very low volume as a reason to check the model. A normal volume cannot establish completeness or name a missing factor. Only one previously studied training group met the strict shared-omission definition. The high-temperature models also had several weak factors, so this evidence cannot isolate the effect of losing just one. The controlled replacement shows why a more direct single-model test would need information beyond local stretch, such as whether the two original scans still share predictable variation after accounting for the code.
