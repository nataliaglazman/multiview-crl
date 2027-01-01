# Stage 418: is there a mixture of the second task's numbers that the code does not say? Described only

Written 29 Dec 2026, about 05:36 GMT, before any of it was run; asked for by the project's coordinator (relay of 05:32 GMT). Processor only, nothing trained, no verdict.

**Question.** The second task's average error is small. It could still hide one mixture of the 256 local-detail numbers that the code does not say at all, as on the coordinator's made-up pictures with spots.

**People.** The 431 that no network was trained on, scans not moved. Every number at mean 0 and spread 1 over the 1,121 training people (the task's own file).
**Lines.** (1) L2's own trained line, saved with each network at step 20,000; its code scaled with the training people's mean and spread (in training: the batch's). (2) A line fitted afterwards on the 1,121 training people, ridge, strength by leave-one-out (both2_418's line): L2, the usual network, the autoencoder, three seeds each. (3) As 2, fitted on 710 training people drawn at random, seed 418, read in the 431 and in the 411 left-out training people.
**Errors.** e = guess minus truth; its covariance over the people; the average diagonal; eigenvalues no. 1, 5, 10, 50, 128. The largest are too high by chance (431 people, 256 numbers).
**The number to quote.** The 431 in two halves at random, 20 times. Mixtures (eigenvectors) found in one half; their error in the other half as a share of that mixture's own variance there; both ways round; average and the 5th to 95th percentile over the 40. Near 1: not said at all. Near 0: nothing that the numbers show can be missing. A mixture found in 215 people is found imperfectly, so the share is, if anything, too low.
**What the worst three mixtures are.** Found in the 159 of the 431 who are not among the 272 whose measures are read. The true values of the three mixtures then say lesion load (T1), the lesion volume from FLAIR and the 253 measures: plain least squares on the training people who have them, R2 in the 272. Beside it: three random mixtures (50 draws: average, 95th percentile). A high value says that such measures show in what the code misses; it does not say how much of the measure the code itself lacks.
**Checks.** The planted case: guesses that leave out one random mixture and have an error of .05 elsewhere must give a share of at least .8, and without the gap at most .3, or the job stops. Same people as the task's file. All finite.
**Not done:** the 8 mm layer (its numbers for each person are not kept).
**Limits.** Only what the 256 numbers show; a straight line only: a mixture held in a curve counts as not said. The 431 have been read many times.
