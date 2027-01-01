# Stage 418, attempts A and B: does an equal spread of the voxels let the drawn ADNI spots be read? Written before any reading.

One processor job on the cluster. Nothing is trained. Asked for by the project's coordinator, under Natalia's words in ATTEMPTS.md.

**Why.** The 32 drawn spots (stage 355, real contrast) read .59 (T1) and .80 (FLAIR) from the scan itself with labels, but .03 and .53 from its 512 loudest patterns (stage 409). The reader with labels gives every voxel the same spread. The loudest patterns do not. The spots sit in white matter, where people may differ little.

**People, scans, reader.** Stage 355's `bank_spots32` (checksums of stage 364). 1,121 training people; 431 others. Stage 409's reader, five folds, brain volume added. A reading is the R2 of the shared amount in the 431.

**Inputs, T1 and FLAIR apart, everything learned on the 1,121.**
- *As drawn*: all voxels that vary between training people.
- *Equal spread*: the brain's voxels (not 0 in at least half of the training people). Subtract the voxel's mean, divide by its spread. A spread below the 5th percentile of the brain's spreads counts as that percentile. Cut at -5 and 5. All other voxels are 0.
- *Turned up*: stage 398's step (floor .01, exponent 1/2, old overall spread), the part outside the training people's patterns left out.
- *Equal spread, then turned up*.

**Attempt A.** Main: the 512 loudest patterns of the equal-spread scans.
- HOLDS: .40 or more from T1 and from FLAIR. IN PART: from FLAIR only. NO: otherwise.
- HELPS: T1 at least .10 above the 512 loudest patterns of the scans as drawn, and the 95% interval of the difference above 0 (2,000 resamples of the 431).

Described only: 256, 128 and 64 patterns; no cut at 5; the scan as drawn read with labels without standardising each voxel; 512 matched T1-FLAIR pairs of the equal-spread scans (stage 398's straight-line pairs, floor .01); the mean spread of the voxels under the spots over the median spread of the brain, in the scans before drawing (`bank_n4_96`).

**Attempt B.** Untrained networks (the step-0 networks of stages 355 and 364, four seeds) on the four inputs: third convolution, last convolution, code. Described only: it chooses no winner by a rule. A change of input counts as a lead if the mean over seeds and the two scans rises by .05 or more at the code.

**Checks. If one fails, no reading is reported.**
1. Checksums of the scans; the same people in the same order; a frozen file of this stage or a used module has not changed.
2. The reader's leave-one-out errors equal real refits on made-up data in the cluster's own version (largest gap 1e-4 of a spread).
3. The 512 patterns as drawn read within .005 of stage 409 (.03 and .53, from its result.json), and so do the untrained third convolutions and codes on the scans as drawn.
4. With shuffled amounts attempt A's two arms read below .05. Other arms that do not are named.

**What cannot be concluded.** These readings use no network trained on the changed scans. That the patterns hold the spots would say the input is worth training on, not that a network will learn them.
