# Stage 396. Do three runs help more for contrastive learning on ADNI?

Written 28 Dec 2026 before scoring a combined code. The user approved one
CPU job on the existing codes, all 253 measures and simulated treatment bias.
No training. Only group statistics may leave the cluster.

## Comparison

Use the 1 mm whole-brain models. Contrastive (R1) and the autoencoder (P1t)
each have 512 numbers per scan and random starts 42, 1 and 2. Compare at
the same steps within each pair, 16,000, 10,000 and 12,000. A code is the
vector of numbers produced for a scan. Concatenate the three runs' codes,
then fit one predictor using the full vector for every measure. Coordinates
of separate runs need not line up. Do this for both models. Costs are three
encoder evaluations per scan, with no additional people.

- Primary comparison for both outcomes uses stage 389's existing choice.
  Within each contrastive run standardise each scan type separately on
  the 1,121 encoder training people, then average corresponding T1 and FLAIR
  numbers. Keep the autoencoder scans side by side. Combined lengths are
  1,536 and 3,072 respectively. Do the same for the single-run baselines.
- Reading controls with equal numbers of inputs for both methods use both
  side by side, both averaged, and T1 and FLAIR separately. Also give each
  method both options, choosing one way across all measures by five-fold
  prediction on the 710 encoder training people with labels alone. Use the
  higher family-balanced score, choosing separately for singles (average
  across the runs) and joined, breaking ties towards side by side. Report
  averaging the three singles' predictions under the primary choices too.
  These comparisons are descriptive.
- Same 982 people, five folds and kernel reader as stages 313 and 371. Score
  the 272 people outside encoder training only. R² means the fraction of
  variation explained on those people. Simulate 100 studies per measure,
  using stage 371's draws, adjustment with a tenth of the penalties, true
  effect 1. Bias is the mean estimate minus 1. The treatment and outcome
  are simulated. Nothing here estimates a real treatment effect.
- Give the four families of measures equal weight, as in stage 371. Report
  the plain mean, the original 84, other 169 and each family separately.
  Compare with the mean of three single-run scores (expected performance
  of one of these runs). Also show each run and check against the best
  single run and the median. There is only one trio. For 95% intervals use
  the same 1,000 draws of the 272 people throughout. Do not resample the
  seeds or refit readers. This is conditional on these runs and fits.
- Reading lead is contrastive minus autoencoder. Bias lead is autoencoder
  minus contrastive. The question is the **change** in each lead from one
  run to three. It widens if the change and the contrastive improvement
  both have intervals above zero. It narrows if the change has its interval
  below zero. Otherwise uncertain. Flag sizes reaching .01 in reading or
  .02 in bias separately. Report both models even if there is no gain.
  No adjustment for multiple comparisons. No claim about new cohorts.

## Checks and expectations

Check code hashes, steps, shapes, order and distinct split membership, 253
names, folds and finite scores. Repeat the earlier single-run readings
within .00001 and the primary bias scores on the old 84 within .00001.
Check that shuffled joined inputs read at most .02 on average. Check that
bias with no adjustment agrees across models. Recount the primary results
from group statistics separately. Stop the affected comparison on failure.

The averaging result was known from stages 389 and 390. Stage 391 found
memorisation, so joins may retain quirks shared only by training people.
My expectation is a positive gain in reading for both methods and a smaller,
uncertain change in the lead. The synthetic gain in bias may not carry over.
