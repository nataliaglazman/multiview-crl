# Stage 392: peel and repeat. Does a second contrastive network, trained on what the first one leaves out, add more than a plain second copy?

Rules by the project's assistant (its notes of 28 Dec 2026, 09:55, 10:06, 10:27, 10:46 and 10:48 GMT), with how I carry them out. Written before any leftover of a real scan was made and before any number of this stage.

**Natalia's approval,** 28 Dec 2026 09:56 GMT, on the card "Train contrastive a second time, on what its first code leaves out?": "Yes, check first, then train". The card: "One processor job checks that both scans still share something in the leftovers. Only then four training jobs (about 14 graphics-card hours in all) and one reading job." Each job once. Nothing else is approved. The project's assistant received the answer and starts the jobs.

**Question.** Contrastive's networks already match T1 to FLAIR almost perfectly, so nothing pushes them to learn more. If what the first code explains is taken out of both scans and a network is trained on the rest, does its code add more to the readings than a plain second copy does?

**Codes** (1 mm, the 16 regions, 32 numbers a region and scan): A = stage 330's F16, seed 42, at its stopping point. C1, C2 = F16 seeds 1 and 2. P = the second network, trained on leftovers, seed 1 (the same start as C1).

**Leftovers.** For each region, T1 and FLAIR apart, everything learned on the 1,121 training people:
1. A straight-line fit from A's 32 numbers (unmoved scans) to the region's voxels, the mean scan taken out, ridge .001 times the mean variance of the numbers. It gives 32 pattern images.
2. Leftover = scan minus mean, minus its projection on the span of the patterns. The same fixed step for everyone: no person's own code enters (stage 391: these networks know their training people by heart, and that part of a code must not come back into both leftovers).
3. Times one number per region and scan type, so that leftovers are as large as scans (root mean square). Zero outside the region.

**Training.** Stage 330's recipe (look-alike batches, moves, evaluations every 2,000 steps, the checkpoint with the lowest held-out loss) plus --imix, seed 1, 16,000 steps. The trainer is stage 301's with one word fewer in the guard that kept --imix from this network. Two things differ from C1, then: the input and the mixing.

**Check before training,** on the 431 people no network was trained on, on 100 principal components a region and scan, learned on the training people. It asks what Natalia was told: do both scans still share something in the leftovers?
- The 32 pairs of directions that agree most between T1 and FLAIR are learned on the training people; how far each pair agrees (correlation) is measured in the new people. The same after 20 shuffles of people, learning included.
- **TRAIN** if in at least 12 of 16 regions the mean agreement of the 32 pairs is above that of every one of the 20 shuffles. **STOP** if not.
- TRAIN is likely and says little.
- Why not a stricter line: the first draft asked for 16 of 32 pairs at .3 or more. On four worlds of drawn pictures (the project's assistant) only 0, 2, 4 and 10 pairs did, yet the second network learned something new and shared in all four.

**Described only, before training; it neither stops nor chooses:** the pairs at .3 or more, and how well A's 32 numbers can still be read from the leftovers, beside the scans (R2, mean over numbers, regions and scan types). The reader learns on the 431 new people, each one read by a fit without that person (exact leave-one-out): a straight line (ridge) and a curve (Gaussian kernel ridge with an intercept; width a quarter to four times the median squared distance), on the 5, 10, 20, 40 or 100 strongest components at equal spread; the best setting for each number is taken on the same errors, so three shuffles of people are shown beside. This can hardly come out badly, because a curve through many directions cannot be learned from 431 people: a low number means no straight-line trace and no strong curved one, not that the first code is out.

**32 patterns, fixed.** More were considered (64, 128, from a curved fit) and dropped before any real scan: that fit predicts nothing in people left out, and its patterns are mostly the strongest patterns of what the first code misses.

**Answer.** Stage 371/376/384's reader: 982 people in five folds, scored on the 272, 253 measures, the four families alike, T1 and FLAIR side by side. D = R2(A + P) minus the mean of R2(A + C1) and R2(A + C2), 1,000 draws of people, 95%.
- **HELPS:** D at least .010 and the interval above 0. **HELPS A LITTLE:** the interval above 0, D under .010. **NO BETTER THAN A SECOND COPY:** anything else.
- If it helps, the gain belongs to the whole second step, leftovers and mixing. Controls that need a new yes: the autoencoder treated the same way, and a second copy with the mixing alone. Until then no word on the lead over the autoencoder.
- Otherwise no second try without a new yes.

**Described only:** one scan; the families; the 37 own parts; ventricles, hippocampus, lesion load; P alone; A + C1 + P against A + C1 + C2; how well P matches new and training people, beside C1; how much of P's numbers the first code predicts, beside C1's; bias left over the 253 measures; the ten measures where A + P gains most over the mean of A + C1 and A + C2 and the ten where it loses most, by name, marked as chosen after looking.

**Checks; if one fails, nothing is compared.** Files by checksum, the same people in the same order. The leftovers of 16 people a region worked out a second way (whole scan, least squares) within .01 of their spread. A's numbers predict nothing of the leftovers in the training people (the largest slope of a voxel under .001 of their spread; the projection makes this so, it tests the code). Before each training, 16 people's windows equal the leftovers worked out afresh from the whole scans. Stage 384's readings of A, A + C1 and A + C2 come out again within .0001. D counted again by separate code within .001, the same word.

**Limits known beforehand.** C1 and C2 could stop as late as step 20,000, P only up to 16,000 (stage 330's lowest held-out losses up to 16,000 are .192, .203, .195 for seeds 42, 1, 2, against .190, .199, .195 up to 18,000). Both scans show the brain's edge, the head's tilt and a person's folds, and no small number of patterns takes those out. The second network may again match people on them and learn little new: that is the main risk, and the check cannot tell anatomy from folds, so TRAIN says little. One run of P. The mean of two copies, C1 and C2, against one P. 710 of the 982 people trained the networks. The 272 have judged many stages.

**Known before, from made-up pictures only** (the project's assistant, 28 Dec; four worlds, one run each; mean reading of seven sizes from the first code plus another): a plain second copy .500; a network on the leftovers with 32 patterns .532 with i-Mix and .534 without; 64 patterns .540; 128 patterns .520. The gain is one factor that the first code misses (lesions: about .00 in the first code and all copies, .19 to .53 in the networks on leftovers). Faint sizes that the first code already reads in part gain no more than from a second copy. i-Mix stays, because on ADNI these networks memorise and in the pictures they do not.

**Expected:** helps 30%, helps a little 30%, no better 40%.
