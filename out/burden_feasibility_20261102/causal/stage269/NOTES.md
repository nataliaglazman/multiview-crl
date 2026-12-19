# Stage 269. How much anatomy is predictable from E512's direction and length?

Rules written 19 Dec 2026 at 09:04 GMT before any scores for this comparison.
One CPU scoring job approved. No training. Stages 251, 260, 265 and 268 are known.
Stage 270 independently compares readers. We use its planned direct Gaussian
kernel ridge settings throughout, changing the input to the readout.

## Inputs and checks

Use stage 251's six exports at 10,000 and 20,000 steps, seeds 42, 1 and 2.
Require the run names, steps, shapes (512 units), finite values, disjoint subject
IDs and order to match the bank as in stage 268. Keep views and seeds separate.

- Raw means the original exported vector x with no length normalisation.
- For each checkpoint, seed and view, fix the per-unit mean and standard deviation
  on the 1,121 encoder training people only. Compute z = (x − mean) / (sd + 1e−6)
  using sample sd as in training. Direction is z / r. Magnitude is r = ‖z‖₂,
  one scalar. Require r > 0, finite results, unit directions and exact recovery
  of z to numerical tolerance by multiplying direction by magnitude.
- This approximates the loss's per-batch standardisation by a fixed transformation
  for new people. It is not a replay of a training batch. Each probe sees only
  its own input. A predictable magnitude need not add to the direction.

Use stage 268's bank, labels and five subject folds over 982 people. Score the 272
unseen by the encoders. Each prediction uses only the other four folds, which
can include other people unseen by the encoders. Keep the original two-stage
image screen (R² at least .10 from one or both views across all 982) and raw
two-stage scores as checks only. Require 710 / 272, 253 targets, 192 head-size
adjusted measurements and 37 residuals after removing the five leading training
patterns. Require the old raw scores within .0005 of stage 251 (10k .2363 / .1893,
20k .2276 / .1874). Stop if any check fails.

## Direct kernel ridge regression

Fit each target directly with a Gaussian radial basis function kernel. Standardise
the supplied features on each outer fitting fold for all three arms. Rescaling
direction coordinates for the probe uses no individual radii. The exponent is
−g times squared distance divided by feature count (512 or 1). Use powers of two
from 1/32 through 8. Centre the kernel on fitting rows, divide by its mean
centred diagonal, and fit an unpenalised intercept. Use 17 log-spaced penalties
from .001 to 100,000 divided by 512 for every arm after kernel scaling. Select
per target by analytic leave-one-out squared error on the outer fitting rows
with the feature and kernel scaling fixed. Record boundary choices.

As in stage 251, average the two views' R² per measure, take the median across
seeds, then average over measures. Also give T1 / FLAIR separately and per-seed
means. Compare direction minus raw, magnitude minus raw and direction minus
magnitude at each step, and 10k minus 20k for each input. Use the same 1,000
paired subject resamples (seed 181) for every comparison, recalculating the seed
median. Intervals are pointwise 95% percentiles conditional on fitted predictions.

## Interpretation

Use stage 268's .010 practical margin. A gain or loss requires a difference of
at least .010 in size with the interval strictly on its side of zero. Call the
change small if its entire interval lies within ±.010, otherwise unresolved.
For magnitude alone, report evidence of prediction when the lower endpoint
of its R² interval exceeds zero. A finding is consistent only if it holds for
both tables and both steps. These tests measure readability and do not identify
causes or measure memorisation. Expectation, low confidence. Direction will
be close to raw and length will predict some anatomy, less than direction.
Only aggregates may leave the cluster.

## Results on 19 Dec 2026 at 09:12 GMT

One CPU job, `burden-s269`, ran 09:09:44–09:11:32 GMT. All six exports, the image
screen and the four original scores passed their checks. Only aggregates came back.
The checksums agreed across the cluster, PC and desktop. The 21 tests passed on the
PC and locally in the adni-analysis environment. They include explicit leave-one-out
refits for one and multiple inputs. The independent stage 270 direct raw R² values
and interval endpoints agreed within 3 × 10⁻¹⁰. On small synthetic examples with
many more columns than rows, numerical differences sometimes changed which of the
smallest penalties won. On a synthetic 785-row fit all 32 choices agreed for each
input when the penalty grids were matched.

The last column gives the paired advantage of raw over direction, with signs
reversed from `rules.txt` for readability. See that file for per-view, per-seed
and checkpoint results and `score.json` for the tuning counts.

| Measurements | Steps | Raw R² | Direction R² | Magnitude R² | Raw minus direction, 95% interval |
|---|---|---|---|---|---|
| Head-size adjusted (192) | 10k | .24122 | .22582 | .02098 | +.01540 [.00583, .02476] |
| Head-size adjusted (192) | 20k | .23041 | .21805 | .00455 | +.01236 [.00607, .01894] |
| Residual (37) | 10k | .19348 | .18100 | −.00857 | +.01248 [.00627, .01766] |
| Residual (37) | 20k | .19089 | .18299 | −.02783 | +.00789 [.00426, .01177] |

**Direction retains most of the score.** Its R² is 94–96% of raw R². Raw leads in
all four comparisons, in each scan type separately, and in each seed averaged over
scan types. All four paired intervals exclude zero. The 20k residual difference
falls below .010 and its interval spans that margin. Only the other three meet
the loss rule for direction. On head-size adjusted measures, raw at 10k leads
20k by .01081 [.00417, .01531]. The residual change is small at +.00260
[−.00498, .00888]. Both direction and raw therefore show some decline on the
first table, with little change after the five main patterns are removed.

**Magnitude alone gives no reliable positive score.** Both intervals for head-size
adjusted measures span zero. Both residual scores are below zero, worse than the
mean of the scored subjects. The magnitude fits varied by seed and often chose
the strongest penalty on residuals (44% at 10k and 40% at 20k). Raw and direction
often chose the smallest Gaussian exponent multiplier (17–41% of fits). The
comparison is conditional on this grid, the selected measures and the fixed fits.

**Reading.** Keep the raw final layer for anatomy prediction and report direction
alongside it for the comparison with cosine training. Two people along the same
direction but at different lengths coincide after normalisation. Keeping length
therefore changes which subjects the Gaussian kernel treats as similar. The
advantage of raw need not imply a separate anatomical signal in length. The
modest size of the change and its sign argue against length normalisation as
a way to improve this readout. These scores do not test whether the model has
memorised subjects or recovered every shared factor.
