# Stage 484 — Entropy and dependence on how a scan was taken

Written before scoring on 31 Dec 2026. Natalia approved SSH to copy the weights only and both networks on the lab PC. No training or person-level transfers. Use seed 42, 2 mm, step 20,000, stage 333 original contrastive and stage 476 F agnostic. Stage 483's variance curves, stage 476's protocol scores and stage 471's original rescan results are known. Expect higher entropy of the variance spectrum for the agnostic network, larger shifts with scanner and movement, and possibly similar ability to recognise the scanning condition.

## Entropy

Use both scans of the same 272 ADNI participants held out from encoder training. Standardise the 512 coordinates across these people per view and network. Absolute scale is arbitrary. There are at most 271 nonzero sample covariance eigenvalues. No claim of estimating the true joint differential entropy in 512 dimensions or of verifying the uniformity in Yao et al.

- Main measure of how widely the variation spreads. Compute the Shannon entropy H in bits of the proportions of variance in the covariance eigenvalues. Report 2^H, the number of equally variable directions giving this entropy. Call it broader if the difference in H is positive in both views and in at least 95 of 100 paired random half samples per view. Also report this measure after normalising each person's standardised vector to unit length as in cosine comparisons.
- Check continuous entropy on 256 common random orthonormal four-dimensional projections of each standardised code. Estimate differential entropy in bits per projection with fifth-neighbour distances, Euclidean balls and the usual digamma correction. Also report the empirical discrete entropy of five signs (above or below each median) on 512 random groups of five distinct coordinates. Both descriptive, with fixed dimensions and sample size. These measure different distributions and are not interchangeable. Spread can reflect anatomy, acquisition or noise.

## Scan effects

Primary evidence from stage 439's real repeat scans. Use stage 471's squared distance between two codes of one volunteer divided by the average squared distance between two independent draws from the 272, each coordinate scaled by the 272's standard deviation. Report per scan type and average T1 and FLAIR equally. Report the ratio of mean squared shifts and the paired difference with 95% intervals from 5,000 paired resamples of volunteers, conditional on the reference group. Check both raw squared distances divided by total reference variance times two and distances scaled by the corresponding within-study spread between people (in the original standardised coordinates). Use the same volunteer weight throughout.

1. ON-Harmony, 20 people, first visit per scanner, average all 15 scanner pairs per person. Compare also repeat visits on the same scanner for the nine people with repeats, descriptively.
2. MR-ART, 147 people, strong movement against still, T1 only. Also describe lesser movement against still when paired.

Call sensitivity higher for each primary test if the lower 95% bound on the paired difference is positive and both alternative scalings agree in sign, lower for the reverse, otherwise unresolved. Require both tests for a general statement about these two changes. Scanner comparisons also include visit differences. Neither effect is the fraction of ADNI code variance caused by acquisition.

Secondary checks separate sensitivity from what can be decoded. Predict the scanner (four scanners used for every one of the 20 volunteers) and strong movement versus still (147) in five folds split by person. Use a fixed linear ridge classifier with one-hot targets, centred training codes and labels, and penalty equal to the average squared length of centred training codes. Report accuracy and paired intervals conditional on predictions. Also change image contrast alone in each of the 272, independently by view, using stage 420's power transform with log power uniform from −.3 to .3. Report relative squared shift and five-fold ridge prediction R² for the applied log power from the changed scan, with stage 483's penalty selection. These checks are descriptive.

Verify the two checksums, counts, shape and finite values. Require stage 483's mean coordinate correlations within .002 and the original seed's two stage 471 squared shifts within .002. Verify entropy on equal and single directions and compare distance calculations two ways. Stop interpretation on a failed check. No code vectors or individual predictions saved.
