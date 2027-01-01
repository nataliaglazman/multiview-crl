# Stage 435. T1–FLAIR matching in groups of four

Natalia, 29 December 2026, “okay can you run this on the cluster with both the matched and random groups of four for all 3 seeds?” Approved the two arms, training and comparison, on Run:ai. Rules written before any job. The 272 people have been used to evaluate earlier methods. This is an exploratory test on the existing split.

## Training

Use the stage 418 L2 training recipe on the same 1,121 ADNI people at 2 mm. Seeds 42, 1 and 2 for each arm. Keep 512 values per scan, 20,000 steps, independent moves, the usual match among 32, and the task of predicting 256 detail patterns per moved scan at weight four. Keep its batches of neighbours in the current codes, refreshed every 500 steps. As the models change their neighbours may diverge. No extra head or anatomical labels for the new task.

- Fit ten shared patterns once using training scans alone. Use four independent moves per scan as in the earlier pattern analysis, the first 300 principal components per scan type and regularised canonical correlation (pairs of linear combinations that agree across scans, ridge .1). Rank on training only. Apply the maps to unmoved scans, standardise each side, average the sides and standardise each of the ten columns. Keep scores and identifiers on the cluster.
- R splits the 32 people into eight fours by a random permutation drawn from seed and step. M starts with the same permutation and swaps pairs between fours to decrease the total within-group squared distance on those ten scores. Stop when no swap helps or after 32 swaps. Each person occurs once. Log the ratio of within-group to within-batch variance for the ten scores. Check that M lowers this ratio compared with R in every pair.
- In both arms standardise each code column over the 32 people as usual. Subtract the four-person mean separately for each scan type and normalise each vector to length one. Add the sum of the two directions' mean cross-entropy at temperature .1, weight one. The correct partner is the same person in the other scan. Use the original 512 values for evaluation. No test-time grouping.
- Check training inputs and order, baseline settings and start, finite losses, complete evaluations and export step, split identities and widths. Resume interrupted training from its last save. No earlier step or best seed selection.

## Reading and decision

Use stage 418 three's reader and bias simulations with the same folds, 272 held-out people, and the fixed three groups of 64 measures. Own variation is what remains after removing five common patterns of the 253 measures. R² is the share of variation predicted. Primary reading combines both scans. Average each third equally over its 64 measures, then average the three seeds. Use the same 1,000 paired resamples of people and seeds for 95% intervals. T1 and FLAIR alone are secondary. Include the saved contrastive and autoencoder models with fine detail (C and A) from stage 418. Reproduce their original numbers first.

1. The primary test passes if M reaches .116 on the faint third, beats R and C with both paired intervals above zero, and beats A by at least .020 with the interval above zero. Show every seed. Report a miss whenever any requirement fails.
2. For the proposed fix also require the strong third to fall by no more than .010 relative to C, and the usual remaining bias over 253 measures to be lower than C and R with paired intervals below zero. Report gentler adjustment separately. Bias uses simulated treatment and outcome on real brain measures.
3. Test the proposed increasing lead separately. Compare M minus A in strong, middle and faint thirds. Require increasing point estimates and a positive lower interval bound on the faint minus strong difference in leads. This tests one strong autoencoder comparator. Report the same contrasts against R.

I expect M to make the task harder and to improve faint R² slightly relative to R, with a real chance of missing .116. The largest uncertainty is whether the extra distinctions are anatomical.
