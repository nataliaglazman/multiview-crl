# Stage 473 – Removing scanner and movement directions from frozen 2 mm codes

Natalia, 30 Dec 2026, “ok run the style removal experiment on all three 2mm models and compare it to removing random directions”. Plan written before running. Lab PC only. Use stage 471's saved networks and stage 439's scans. Keep the codes, projections, predictions and individual rows in memory. Save group results only.

## Plan

Use stage 462's three models at 20,000 steps, seeds 42, 1 and 2. Contrastive combines the whole-brain cross-scan match with local matches. Local uses the local matches alone. The matched autoencoder combines reconstruction with the same local task. Each scan has 512 numbers. No encoder training or diagnosis-specific choices.

Test the two changes separately. Use paired T1 and FLAIR on ON-Harmony first visits for scanner differences, all scanner pairs per person. Use MR-ART strong movement minus still on T1, the only view available there. Learn separate directions per view. Centre and scale each code coordinate on the 710 ADNI training people. Find the first directions of the matrix of within-person differences by singular value decomposition. Keep the mean shift. Subtract each code's orthogonal projection on the first 1, 2, 4, 8 or 16 directions per affected view. Compare with zero removed and 32 random orthonormal sets, drawn from Gaussian vectors in the same scaled space, nested across counts, independent by view, paired across models and seeds.

- Rescans. Split volunteers in half five times with fixed random seeds. Learn on one half and score the other, then swap. Random and zero removal use exactly those test people. Compare squared distance within each person to mean squared distance between ADNI training people after the same removal. Also show the fraction of between-person variance retained. Check for a false shared shift in predictions of the 253 measures, in units of each reading's spread in the 272 held-out ADNI people. Use stage 439's corrected squared mean shift, combining only pairs of volunteers tested together for a given scanner pair (at least eight in the full set) or for movement. Also measure individual root mean square changes. Random directions and zero removal need no volunteer fit.
- Costs. Learn directions on all volunteers of the relevant study for independent evaluation on ADNI. Fit linear ridge readers on 710 people and test on the other 272. Use the same ten-fold penalty choice as stage 439 for each anatomical target on intact codes, then refit coefficients at those penalties after each removal. Report variance explained (R²) for 253 whole measures, their independent parts after removing five common patterns fitted on the 710, and the faintest 64 independent parts, with stage 462's weights. Use T1 for motion, both views for scanner. Test simulated bias with the same 100 treatment and outcome draws per measure as stage 462. Use a linear reader with penalties selected on training people, fixed across removals. Report mean estimated effect minus the true effect of one. This is a sensitivity check with a different reader from stage 462.
- Confirmation. Check independent anatomy with stage 462's five-fold nonlinear reader on both views, leaving FLAIR unchanged when cleaning T1 for movement. Require intact whole, independent and faint scores per seed to agree with the saved groups within .0001. Check the two main counts against the first four random sets using this more expensive reader.
- Main comparisons set from the older stage 439 results are one direction for movement and eight per view for scanner. Expect movement to shrink more easily. A useful result would reduce the code distance and shared shift beyond random while costing less than .01 independent R² and adding less than .01 bias against intact. Also report any loss on faint measures. These are descriptive margins. Report the full sweep and paired uncertainty for the main comparisons, resampling people and seeds with the fitted directions held fixed. This is an exploratory study on familiar cohorts. It cannot test transfer to unseen scanners.

## Extra control decided after the first rescan results, 15:05 GMT

Eight learned scanner directions remove 8–11% of the variation between ADNI training people, while eight ordinary random directions remove about 1.6%. Check if the difference in variance alone explains the improved stability. For each view rotate the learned directions into the principal axes of the ADNI training codes. Independently flip the sign on each axis (one sign shared by the whole set), then rotate back. This randomization preserves the amount of variation removed along every axis, including the total, to numerical precision. It may leave some overlap with the learned directions. Run 32 such sets at the two main counts for held-out rescans and the linear anatomy test. This extra analysis is descriptive.

## Implementation and checks

From this directory on the lab PC with monai_env active, run the following commands. The four analysis programs use the original local staging area read-only. All outputs under this directory are aggregate statistics. The summary and plot can be recreated from the four aggregate NPZ files alone.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python test473.py
python nonlinear473.py
python linear473.py
python bias473.py
python matched473.py
python summary473.py
python check473.py
python figure473.py
```

- The 27 original nonlinear anatomy scores matched the saved values within 0.000000025. The earlier stage 471 scanner and movement checks use the standard deviations of actual anatomical measures. We reproduced those in the original units to rounding. The planned rescan comparison uses the spread of predicted measures. The first check compared different units and was corrected before interpreting the rescan results. A NumPy iterator error during the initial check was also corrected.
- Each rescan volunteer contributes only to evaluations in which their own data were absent from the direction fit. Distances give equal weight to each volunteer. For the shared shift use the 24 scanner pairs with at least eight volunteers, weighted equally, and the single strong movement comparison. For each pair, average the products of changes in predicted anatomy over distinct volunteers tested together, pooling across the five splits. Average over measures and scanner pairs, then take the square root. This estimates the size of the shift shared between people. The individual score uses mean squares instead of cross-products.
- All ten-fold ridge penalties were chosen before projection using the ADNI training data. The 25,300 simulations share the saved study design and the exact random draws. Their separate treatment and outcome penalties use generalized cross-validation on the same 710 people and the same ridge grid. For each removal we refit both sets of coefficients subject to orthogonality to the removed directions. Synthetic tests compare the fast refits with direct solutions, penalty selection with explicit training prediction matrices and the shift statistic with direct pair counting.
- The nonlinear check uses the original five-fold reader on 982 ADNI people, each person's prediction made without that person. Only the 272 unseen by the encoder are scored. This reader uses four random sets at the main counts. All linear tests use 32. The original four anatomical families count equally for anatomy and simulated bias. The faintest 64 count equally within that subset. The bootstrap uses 1,000 paired resamples of people and training seeds. The comparison columns in paired.csv subtract the mean random result or the intact result, as marked.


## Reading, 30 Dec 2026

All six planned comparisons meet the descriptive margins. Relative to intact predictions, the common movement error fell by 88–89% for one T1 direction. Eight directions per scan type removed 62–64% of the scanner error. All three seeds improved for all three models relative to the mean of each random control. At these counts the individual error, shared shift and code distance each beat all 32 ordinary and 32 equal-variance random sets, averaging over seeds. The independent anatomy and faint changes with the original reader are small and uncertain. Whole measures lost up to .0039 R². The simulated bias increased by .003 for motion and about .006 for scanner. No reason here to choose cleaning for better causal adjustment. The contrastive advantage over the autoencoder remains about .022 independent R². The separate check of the tables agrees on 696 estimates and 36 control comparisons. See [results](RESULTS.md) and [figure](comparison.png).
