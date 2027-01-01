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

## 5. Small windows and the patterns that T1 and FLAIR share, without any network
Written 2026-12-28 16:02:04 GMT at the request of the project's assistant (its note of 16:01 GMT), before any code for it exists and before any number is computed. (The text above is unchanged; its copy is ADDENDUM_1510.md.) Described only; it does not touch the five networks, their rules or the landscapes. Processor only, nice 19, 4 threads.

- **Scans:** stage 302's, as drawn and unmoved, exactly the input of the usual networks (no further scaling). 2,000 training people, 1,000 test people.
- **Windows:** cubes of 16 x 16 x 16 voxels on the fixed grid of the 64 x 64 x 64 scan, step 16 (64 cubes at most). A cube is kept if at least 200 of its voxels vary between the training people, in T1 and in FLAIR. Nothing is placed on the spot. Known beforehand: the spot's centre, voxel (35, 38, 38), lies 3 voxels from a border of its cube, so the grid cuts it.
- **Patterns:** in each cube, T1 and FLAIR apart, the 64 loudest patterns (principal components about the training mean) of the training people.
- **LOUDEST:** the 8 loudest patterns of each cube, natural size, all cubes side by side.
- **SHARED:** canonical correlation between the 64 T1 and the 64 FLAIR patterns of the cube, each at unit spread in the training people, no penalty. The 8 best matched pairs, T1's side for T1 and FLAIR's for FLAIR, as they come (unit spread).
- **Reader:** stage 326's, "natural size" as in point 4 (random rotation of all numbers, seed 398, one block).
- **Main question:** does SHARED (step 16) hold the spot, own part .40 or more in T1 and in FLAIR?
- **Described beside it:** LOUDEST; the other seven factors for both; both beside the 11 numbers of stage 302's random-batch codes, seeds 6 to 10, two blocks, spot only, median; both at step 8 (overlapping cubes); SHARED learned on 1,121 of the 2,000 training people, five random draws (seeds 0 to 4), patterns and matching learned anew.
- **Check, shuffled partners:** SHARED learned with T1 of one training person and FLAIR of another (three shuffles, seeds 0 to 2; within one shuffle the same in every cube). The matching then finds nothing real, but its 8 directions are still random mixes of the cube's 64 patterns, so this code can hold part of what the 64 patterns hold. It is therefore not expected to be exactly 0; it is the floor that SHARED has to beat. Reported whatever it says. Beside it, SHARED with the test people's rows shuffled, which must read about 0.
- **If time is short** (more than 40 minutes): step 8 is dropped first, then the five draws.

2026-12-28 16:24:41 GMT, point 5: step 8 was dropped, as the plan says, before any reading (it was not finished after 10 minutes and the training on the card had become slower). The reading runs with 2 processes instead of 4.
