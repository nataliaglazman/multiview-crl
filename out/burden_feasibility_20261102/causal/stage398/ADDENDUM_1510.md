# Stage 398, addendum: measures that are described only
Written 2026-12-28 14:24:08 GMT at the request of the project's assistant (its note of 14:23 GMT), while the five networks train and before any code of theirs is read. The frozen rules (RULES.md), the runs and the pass line do not change. None of this enters the verdict.

1. **What the 11 numbers are made of.** In the 1,000 test people, how much of each number of the code (step 20,000, unmoved scans) the eight known factors explain: once by straight lines (ridge), once by a curved reader (Gaussian kernel ridge). Five folds over people, settings chosen inside each fold. Mean over the 11 numbers, for T1 and FLAIR, beside the same for Wr's codes of the same seeds. The part that only the curved reader gets is called bends. Reason: whitening may make the bends of the loud factors as loud as everything else, so that 11 numbers fill up with them before the spot's turn. In the same way, but beside it: straight lines plus squares and products of the factors.
2. **The most a code could hold.** The spot's own part read with labels from the changed scans and from the unchanged ones by the same readers, fitted on the 2,000 training people and scored on the 1,000 test people: stage 302's reader of the cube around the spot, and a ridge on all brain voxels. The first knows the place, the second does not.
3. **Over training.** For every run the kept checkpoint at which the spot reads best (the lower scan), and there the match of T1 and FLAIR in training people and in new ones. The best of ten checkpoints is picked after looking, so it is biased upwards.

If the networks miss the spot, nothing new is started.

## 4. The scans' loudest patterns, without any network
Written 2026-12-28 15:09:47 GMT at the request of the project's assistant (its note of 15:08 GMT), before any of it is computed. (The text above is unchanged; its frozen copy is ADDENDUM_1424.md.) Described only, no pass line of its own. Processor only, nice 19, 4 processes of one thread.

- Scans as drawn (stage 302's bank, unmoved), T1 and FLAIR apart. Patterns: principal components of the 2,000 training people's brain voxels (those already saved in fit_t1_04.npz and fit_flair.npz, i.e. before any turning up). Numbers of the 1,000 test people: the scan minus the training mean, projected on the K loudest patterns, K = 11, 44, 64, 128, 256, 512.
- Read: the own parts of the spot and of the other seven factors (this simulation has eight, not eleven).
- Reader A, stage 302's (tally.read_view: kernel ridge, five folds within the 1,000 test people), unchanged. It scales every number to the same spread and its kernel widths are fixed numbers meant for about ten inputs. With hundreds of inputs two people always look far apart to it, so a low reading at large K can be the reader's fault.
- Reader B, stage 326's reader for wide codes (read326.read, same folds; its kernel widths go with the number of inputs). Twice: every pattern scaled to the same spread, as in A; and "natural size", the K numbers first turned by a random rotation, so that the scaling cannot make quiet patterns as loud as loud ones.
- Beside a code: the K numbers next to the 11 numbers of stage 302's random-batch codes, seeds 6 to 10, spot only: reader A on all numbers together, reader B with patterns and code as two blocks (K = 64, 256, 512 only, for time).
- Checks: reader A on the five codes gives stage 302's saved readings; the bundles' people are the bank's test people; the codes of shuffled people read about 0.
- "Holds" is the stage's line, .40 or more in both scans.
