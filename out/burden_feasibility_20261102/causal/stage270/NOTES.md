# Stage 270. Does the anatomy readout itself limit E512?

Rules written 19 Dec 2026 at 09:04 GMT before scoring. The user clarified the request after
stage 268 and approved one CPU job to compare four readouts. Known results include stage
251's original scores, stage 260's wider tuning, stage 265's 10k scores and stage 268.
Only the prediction method changes. No training of encoders, joining seeds, directions,
magnitudes or selection of checkpoints.

## Fixed comparison

Stage 251 E512 at 10k and 20k. Predict FreeSurfer measurements from all 512 features of
one view and one seed at a time (T1 and FLAIR, seeds 42, 1, 2). Same 982 people, original
five outer folds and label processing as stages 251 and 268. The prediction for each
person comes from a readout trained on the other four folds. The 272 scored people are
unseen by the encoder. Other members of that group can be in a readout's fitting folds.
Keep the original image-defined set of 192 whole measures and 37 residual measures
(removing the training table's first five principal components). Each measure's score is
the median over seeds of the two views' mean R². Average over measures.

1. Existing two-stage readout. Stage 187's ridge fit followed by a Gaussian kernel fit
   to in-sample residuals. Reproduce stage 251 with its original settings. Also repeat this
   same method with stage 260's wider grid as a control for changing tuning alone.
2. Linear ridge alone with the wide first-stage grid, 17 penalties from .001 to 100,000.
3. Direct Gaussian radial basis function (RBF) kernel ridge, fitted to the target itself.
4. Joint linear and RBF kernel ridge. Fit one model on a weighted sum of both kernels.
   RBF fractions .25, .5, .75. One common penalty per fit.

All settings are picked per target using only the outer fitting rows. Same fold-wise input
standardization. For 3 and 4 use an unpenalized intercept, center each kernel on fitting rows
and scale it to mean diagonal 1. Gaussian exponent −g times squared distance divided by 512,
g from 1/32 to 8 in powers of two. Use the linear penalty grid divided by 512 to match
kernel scale. Select by analytic leave-one-out squared error with the outer fit's feature
scaling fixed. Record setting frequencies to check boundary choices. Keep the established
two-stage implementation intact, including its residual tuning. Report also the change
from wide linear to wide two-stage to isolate what the second stage adds.

## Rules

Require all six exports and the stage 268 ID, split, size and finite checks. Require 710
training / 272 new scored rows, the original measure counts and reproduction within .0005
of the following whole / residual scores at each step.

| Steps | Original settings | Wider settings |
|---|---|---|
| 10k | .2363 / .1893 | .2401 / .1940 |
| 20k | .2276 / .1874 | .2287 / .1912 |

Compare each alternative to the original settings and report the wider control separately.
For each step and table, a gain means at least +.010 with the paired 95% interval above
zero. A loss is the reverse. Call it small if the whole interval is within ±.010, otherwise
unresolved. Use stage 268's same 1,000 paired resamples of people with the seed median
recalculated, conditional on fitted predictions. Report all contrasts as pointwise.
A consistent gain requires the same method to pass on both tables at both steps. Attribute
it to the form of the readout only if it also passes against the wider control.
Expectation, low confidence. Linear alone should be close to the wider two-stage readout
because the nonlinear correction was strongly penalized. A joint kernel may recover small
gains. No clear prior for the direct RBF. Only anonymous aggregates return.

## Build

19 Dec 09:07 GMT. All 23 local tests passed. Checks include explicit leave-one-out
refits for a Gaussian and a joint kernel with free intercept, equivalence of the
normalized linear kernel to ridge, agreement with the original and wide implementations,
held-fold label perturbation and an independent calculation of the score on stand-ins.
In score.json the tuning bin counts follow readers270.GRIDS in ascending order.
For RBF and joint ridge penalties divide the recorded grid by 512.
The original and wide references are fixed in score268.BASE and score270.WIDE.
The reporting script checks both and returns aggregates only.

## Results, 19 Dec 09:11 GMT

The 23 tests passed on the research PC too. After checking the inputs and copies we
submitted one CPU job, burden-s270, at 09:07:59 GMT (score270.py dc17ef3ea627 and
readers270.py bd22813a7976). All 12 combinations of step, seed and view finished.
The scoring pod succeeded at 09:10:28 and the job wrote DONE. Run:ai later marked
the workload Failed with a cluster connection warning. The two aggregate files matched
on the cluster, PC and local machine (SHA-256 prefixes dc52f858b49b and e1b5b5e5fc27).
Both readers of the aggregate file reproduced rules.txt. No second job was submitted.

Checks passed for the splits, measures and all eight reference scores. Held-out mean R²
over the same 272 people is shown below. The last row checks tuning alone.

| Method | 10k whole | 20k whole | 10k residual | 20k residual |
|---|---:|---:|---:|---:|
| Existing two-stage | .23632 | .22764 | .18930 | .18744 |
| Linear ridge | .23977 | .22771 | .19289 | .18999 |
| Direct RBF | .24122 | .23041 | .19348 | .19089 |
| Joint linear and RBF | .24133 | .23225 | .19480 | .19315 |
| Existing two-stage, wider tuning | .24011 | .22866 | .19396 | .19116 |

**No method reached the .010 gain criterion.** The joint kernel had the highest point
score in all four comparisons. Its gains over the original were +.00501 and +.00461 on
whole measures, +.00550 and +.00571 on residuals. All four pointwise paired 95% intervals
exclude zero. The whole-measure changes are small by rule. The residual intervals extend
above .010, so those two comparisons are unresolved by rule.

The joint gains against wider tuning were +.00121 and +.00359 on whole measures, +.00085
and +.00200 on residuals. All four intervals cross zero and stay within ±.010. The wider
two-stage fit improves on its linear step by only .00035–.00117. Its RBF scale reaches
the upper end in 99.8–100% of fits, and the penalty in 85–90%. Direct RBF and joint
fitting bypassed that residual step without a large gain. The joint fit often selected
the largest RBF weight tested (.75). These comparisons cover the specified kernels,
settings, seeds and checkpoints. They cannot bound the performance of other readouts.

Keep the existing readout for continuity. Report the small joint gain and the wider-grid
comparison together. See rules.txt for the intervals, separate views and tuning counts.
