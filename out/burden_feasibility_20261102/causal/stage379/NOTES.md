# Stage 379. Does the source scan add predictive information at different scales?

27 Dec 2026. Rules before new measurements. No new subjects, encoder training or remote jobs. Retrospective because earlier outcomes are known. One saved model and paired scans at a time. The rules use no true factor, location, other run, recovery result or training group. Freeze and hash predictions before joining recovery labels. Use the same generic calculation at all locations.

## Data and comparison

Use the 130 stage 378 models. The primary 100 contain 67 failures and 33 passes at the established recovery rule (at least .40 of each factor's independent variation recovered by the nonlinear reader in both views). The high-temperature group has five runs all weak on burden and sulcal variation. The extra 20 W/Wr runs failed on the same faint spot in both views and passed the rest. Ten H11 runs passed including a stronger spot. They have the same width but use a different image bank. Do not pool the banks for a ranking claim.

Use the first 1,500 existing training people for fitting, the last 500 for choosing predictor settings, scales and locations, then the 1,000 held-out test people only for measurement. The encoder has seen the training people. Use only the source view's code for each direction. Score T1 to FLAIR and the reverse. Normalize every raw image by its own foreground mean and standard deviation, retaining the zero background. A gain is the decrease in squared error divided by the target variation on the same people (change in R²). A .03 gain means three extra percentage points of variation explained. Report each direction and their mean.

## Two tests

1. **Whole scan.** Predict the opposite image at full resolution and with averages over cubes of side 2, 4, 8 and 16 voxels (a voxel is one small image element). Use a nonlinear ridge predictor on standardized code, with constant, linear and Gaussian kernels added together. Choose Gaussian distance coefficient (.05 or .5 divided by code width) and penalty (.0001, .01, .3) by the mean validation error relative to variation across the five scales. For the augmented model add a linear kernel of the entire original source scan, centered on the fitting people and scaled to mean diagonal 1. Keep the code kernel and penalty, choose extra kernel weight from 0, .01, .3 and 10 by validation gain at each scale. Zero allows the original fit. Use image inner products to score all voxels exactly without learning a separate neural network.
2. **Local test, primary warning.** Tile the scans with cubes of side 4, 8, 16, 32 and 64. Represent each cube by eight subcube means. Keep cubes with mean foreground coverage at least 20% on fitting scans in both views. At each location predict those eight numbers from the code, using the same selected code predictor as above for both target and source. Compute training errors leaving each fitting person out (exact ridge formula with preprocessing fixed). Fit a linear ridge correction from the eight source errors to the eight target errors at that location, penalty .05 times the mean diagonal of the source error scatter matrix. On validation and test people, add this correction using their source patch and source code only. This nested model keeps the code-only prediction intact when the correction is zero.
3. Select one cube per scale on the 500 validation people by the largest mean gain across the two directions. Select the best of these five on validation only. Record test gains at every scale, for that winner, and the average over all eligible cubes. For whole images choose one resolution by validation mean gain as well. Compare against permuting the added source information among test people (source error for the local test, raw scan for the whole test) with the code and target unchanged. No test search for a winner.

## Decision and checks

- Report the gain even if too small for a warning. Call the selected gain positive with evidence if its person-level paired 95% interval is above zero. Use the normal interval on the mean paired reduction with test target variance as fixed units, combining the two directions per person. Report half-sample repeatability. These intervals condition on fitted models and on the observed scale of variation.
- Warn when the selected gain reaches .03 and its lower limit is positive. Report .01 and .05 as checks, no refitting. Evaluate how often the rule catches a failure and how often it flags a pass. A reliable warning needs at least 80% caught overall and in each of the three shared-miss groups, and at most 20% false alarms in the original and H11 passes separately. Compare to stage 373 relative volume and stage 378 scan errors on the same models. Report ranking by all incomplete/complete pairs and by pairs within the same training method, with half credit for ties. Report the average gain as an alternative ranking. Models use the same people, pairs overlap.
- Check each file against stage 378, verify the fitting and testing arithmetic independently for one model, and verify the source and target order. Test made-up intact, omitted, noise-replaced and reversibly bent codes. Continue to the requested trained-model comparison even if a control fails. A failed control limits interpretation.
- **Separate after scoring.** Supply the true content as a control and repeat with one factor removed on the same subjects. Test all factors through the same procedure. On the spot banks also check if the blind winner overlaps the spot and whether the correction predicts its independent variation. For a location check choose the cube containing the spot center at every scale only after freezing the blind scores. Compare gains there against adding the spot back to a code or to an oracle missing it. These labeled checks cannot improve the warning or set its threshold.
- Expectation. The scan should improve some held-out predictions even for models that pass recovery. Fine scales may reveal weak factors hiding in averages. I expect difficulty distinguishing a lost factor from imperfect prediction of information already present. A pass in a recovery test is an operational definition, not proof of exact information preservation.

## Coverage correction before any prediction

At 19:40 GMT the input-only count for the main bank gave 912, 136, 8, 0 and 0 eligible cubes. The whole normalized field is only about 16% foreground. Keep the original 20% coverage for 4, 8 and 16. For 32 and 64 use 10% to include the two coarse scales. No model output, prediction or gain had been inspected in this test.

## Results on 27 December 2026

**Yes for prediction. No for a reliable warning that a model missed a factor.** The original scan helped in all 130 models at the resolution chosen on validation people. More detail gave larger gains, even on codes that passed the recovery test. A short list of locations looks worth investigating for finding local omissions.

The code is the model's list of numbers for one scan. T1 and FLAIR are the two types of scan. The predictor gets either the T1 code alone or the T1 code plus the T1 image when predicting FLAIR. Then we reverse the roles. A voxel is one element of a 3D image. All numbers below are held-out changes in the percentage of target variation explained, in percentage points, averaged across the two directions before taking medians across models.

**Clarification of the earlier grading shorthand.** The [original 100 decisions](../stage373/NOTES.md) required .40 recovery of the worst linear combination of independent factor variation, as well as the ventricle–burden plane, in each view. This is stricter than checking named factors individually. The named omissions are graded separately on each factor's own variation (what is left after accounting for its causes). In the extra 30 the per-factor pass rule agrees with all archived decisions. We kept every earlier decision and corrected the explanation in stage 378. Failing to recover a factor does not prove absence of all information about it.

### Adding the whole original scan

The scan entered at full resolution. We varied the resolution of the **target** by averaging it into successively larger blocks. This is a single-model comparison. No other encoder, anatomical label, spot location or true factor is used.

| Block side, voxels | All 100 | 33 passed | 67 failed | 20 missed faint spot | 10 passed, stronger spot | Warnings on failures /67 | False alarms /33 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, full image | 11.03 | 9.54 | 13.23 | 11.16 | 11.56 | 67 | 33 |
| 2 | 5.28 | 3.79 | 7.03 | 4.20 | 4.27 | 65 | 30 |
| 4 | 3.46 | 1.66 | 4.81 | 2.22 | 1.30 | 52 | 1 |
| 8 | 2.62 | .93 | 3.93 | 1.96 | .55 | 47 | 0 |
| 16 | 1.24 | .38 | 2.48 | 1.93 | .27 | 28 | 0 |

Validation chose full resolution every time. Across the original models, the median share explained rose from 83.24% to 94.22%. The median paired gain was 11.03 points. The gain was positive in each direction and each test half in every model across the three banks. The original 100 gained a median 10.31 points predicting FLAIR from T1 and 11.52 in reverse. A shuffled extra scan gave no gain meeting the three-point threshold in any of the 130 tests. Breaking the pairing of the raw scan and code can produce very large negative scores.

**The most interesting intermediate resolution is exploratory.** At side 4, the rule caught 52/67 with 1/33 false alarms, compared with 25/67 and 1/33 for [relative volume](../stage373/NOTES.md). It also caught 4/5 in the group missing burden and sulcal variation. We noticed this resolution after comparing all five. It was never the validation winner. It failed the test of a common missing factor.

| Same architecture, 11 outputs | Code alone | With scan | Median paired gain | Warnings |
|---|---:|---:|---:|---:|
| Faint spot missed, local training batches (W) | 97.47% | 98.23% | .76 | 0/10 |
| Faint spot missed, random batches (Wr) | 94.35% | 98.11% | 3.76 | 10/10 |
| Stronger spot recovered (H11) | 96.86% | 98.17% | 1.30 | 0/10 |

The code-only predictions differed between the two [faint groups](../stage302/NOTES.md) even though they failed on the same factor. With the scan they reached very similar results. The [stronger spot](../stage351/NOTES.md) used a different image bank, with changes beyond strength. It is a check on generalization, not a controlled effect of contrast. Each column is a separate median.

### Adding the corresponding local region

We used a uniform tiling of the image. Each region has eight subregion averages. We measured how much of the other scan's prediction error can be corrected from the source region, beyond what is already predictable from the source code. We chose the best location for each size using the 500 validation people. These local gains have different denominators from the whole-image gains.

| Region side, voxels | Eligible regions | 33 passed | 67 failed | Faint spot missed | Stronger spot recovered |
|---|---:|---:|---:|---:|---:|
| 4 | 912 | 33.75 | 36.24 | 27.03 | 22.95 |
| 8 | 136 | 7.63 | 15.79 | 5.63 | 4.80 |
| 16 | 8 | .85 | 3.95 | 1.66 | .48 |
| 32 | 8 | .39 | 2.25 | 1.72 | .36 |
| 64 | 1 | 2.16 | 3.88 | .71 | .46 |

**All 130 selected a region of side 4. Both the local and whole-image warnings fired on all 130.** The 1, 3 and 5 point cutoffs all give this result. Each chosen gain had its lower interval above zero. Hundreds of small regions can cross three points in a single model. Choosing the largest gain conflates missing information with difficulty predicting fine detail.

### Ranking and controls

The 2,211 pairs each contain a failure and a pass from the original 100. Higher gain is the riskier model. Within-method ranks use the same 120 overlapping pairs of 55 models in seven training groups as [stage 378](../stage378/NOTES.md). Pairs share subjects and models. A ranking can work even if a fixed threshold fails.

| Score | Correct across groups and within | Correct within method |
|---|---:|---:|
| Relative volume, smaller is riskier | 64.2% | 75/120 |
| Prior shared scan errors | 37.8% | 50/120 |
| Whole image, validation winner | 83.2% | 85/120 |
| Local region, validation winner | 69.8% | 98/120 |
| Whole image, average across resolutions | 89.6% | 94/120 |
| Local gains, mean over regions then equally over sizes | 92.7% | 99/120 |
| Prior internal features, each scan's own code | 69.8% | 114/120 |

- [Simple controls](controls.json) gave no warnings for intact codes and 3/3 for a deletion or replacement with unrelated noise. Both methods also flagged 3/3 harmless reversible changes of coordinates. The extra scan can help when the predictor struggles to read a complete code.
- Giving the predictor [all seven true values](attribution_main.json) still gave 15.69 points for the whole scan and 34.60 for the chosen region. Omitting brain size increased the whole gain to 33.87. Omitting burden reduced it to 14.51 while increasing the best local gain to 51.90. The direction of a change is not guaranteed.
- In the [faint bank](attribution_faint.json), dropping the spot from the true inputs raised the gain at its location from 1.13 to 15.00 points, while the largest local gain decreased from 36.81 to 34.58. On the [stronger bank](attribution_strong.json) the same local comparison went from 10.12 to 67.68. These labeled controls came after the scores were frozen.

## Does the test locate the common omission?

**It gives a useful clue for the faint spot.** Location was hidden while scoring. The single winning cube missed the spot center in all 20 runs. We then compared the entire validation ranking with the center, after seeing the results. The fine cube containing the spot ranked **second to fourth out of 912 in every run**. It also came in the first five across all 1,065 regions every time. All 20 chose the same different cube first. In that winner the correction explained at most .0032 of the spot's independent variation in a separate linear read. Simply taking the biggest gain would have selected the wrong location.

At the actual center, the median test gain was **18.70 points** with side 4, **2.97** with side 8, **1.14** with side 16, **1.16** with side 32 and **.71** with side 64. At side 4 it was 29.31 points going from T1 to FLAIR and 8.43 in reverse.

[Exploratory checks](followup.md) reused these same people and model runs. The list length of five was chosen after seeing the faint spot's ranks. The controls below use the hidden answer to test the original scoring procedure. None changes the original scores.

| Input for predicting the paired scan | Median gain at the spot, side 4 | Validation rank range | In first five /20 | Median largest local gain |
|---|---:|---:|---:|---:|
| Original code | 18.70 | 2–4 | 20 | 27.03 |
| Code plus spot values shuffled among people | 19.82 | 2–6 | 16 | 27.75 |
| Code plus the correct spot value | 1.42 | 647–850 | 0 | 27.23 |

The gain at the spot fell for all 20 when the correct value was supplied. Every one fell below three points. The shuffled column retained a gain above three points in all 20. The gain in the highest-ranked region hardly changed. The 4-voxel whole-image comparison still flagged 10/20 even after adding the true value. The size of the local change and its specificity to the correct extra information support the idea that a model's spatial pattern of gains can help find a common omission. A warning based only on the largest value missed this distinction.

**Where this failed to generalize.** In the separate stronger-spot models the center ranked 20–93 out of 912 despite a median gain of 9.22 points there. On the original bank the intended lesion center ranked in the first five in only 1/25 models missing lesion size in both scans, 0/4 weak in one scan, and 0/71 passing that factor in both. It was 1/5 in the high-temperature subset. Position can move with anatomy. A more permissive check after seeing those ranks counted a selected cube touching the intended cube, even at a corner. It found 21/25 misses but also 55/71 passes, and included the stronger spot in 10/10 passes. This loss of specificity matters. The 20 faint models are repeated runs at one site on one bank.

**Practical use.** Keep per-location gains and show a short list of places to investigate alongside uncertainty about the cause. The evidence here does not justify certifying a model or assigning a factor name to a location on unlabeled data. A clean next test needs a fixed list length, several previously unseen sites or independently varied signal strengths, and codes that retain the feature under the same imaging conditions. The same subjects can be reused for controlled image changes with the split kept fixed.

## Verification and files

- The [rules](rules.md) include the foreground correction before any prediction. The [frozen scores](scores_before_join.json) and [manifest](manifest.json) precede recovery labels. The score file's SHA-256 is `b5afef1ba163bedaf22e7bac4c17231279c5ac98886f9ece39b055d47e332c1c`.
- Each code archive and checkpoint matched the previous hashes. We recounted the individual scores and decisions for all 1,300 model and scale combinations. A separate CPU calculation reconstructed the winning local patch and a 16-voxel pooled target from the raw images for plain seed 6. Both directions matched within 5.2 × 10⁻⁸ in gain.
- The original grades were left intact. To inspect lesion size separately, we needed individual reads for 45 models archived only with the worst direction. We reproduced the nonlinear predictions with the same nested folds and settings, checked two existing per-factor files and matched the earlier worst scores to within 1.6 × 10⁻¹².
- [Plot](comparison.png) · [Plot data](scales.csv) · [All scores by scale](per_scale.csv) · [Group results](summary.json) · [Location ranks](locations.csv) · [Matched controls](matched.json). The dotted warning line in the plot refers to the gain threshold. The rule also required a positive lower interval.
- Run in this folder with the existing synthetic banks, stage 378 inputs and local GPU in `monai_env`. The files containing image inner products and region features are intermediate data. Original weights were unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B inputs.py
python -B measure.py
python -B report.py
python -B audit.py
python -B attribute.py
python -B compare.py
python -B findings.py
python -B followup.py
python -B plot.py
```
