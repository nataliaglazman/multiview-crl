# Stage 418, attempt D: do equal-spread patterns also help with the 253 real measures? Written after attempt A was read and before attempt C, and before any reading of these sets.

One processor job, nothing trained. Asked for by the project's coordinator (attempt A, point 4). People, 253 FreeSurfer measures, five folds, reader, studies and bias are stage 384's (982 people, scored on the 272 new ones, both scans side by side), its code imported. Scans: `bank_spots32`, those of stage 364's networks; the drawn spots are random and unrelated to the measures.

**Sets of numbers (512 a scan).**
- *as drawn* and *equal*: the 512 loudest patterns of the scans as they are and at equal spread (RULES.md), learned on the 1,121. In two forms: *natural size* (turned by a fixed random rotation, so that the reader's scaling can't make quiet patterns as loud as loud ones) and *each pattern scaled alike*. Natural size decides, because stage 323 found that scaling each pattern alike costs plain patterns bias.
- *predict the other*: attempt C's 512 numbers, both forms; described.
- *contrastive codes*: stages 355 and 364, real contrast, step 20,000, seeds 42, 1, 2, 3; and the same networks at step 0.
- *whole scan*: every voxel, each scaled alike; described, as what the reader can get.
- the region codes of stage 384 (seed 42), as a gate.

**Questions** (gentler adjustment, families counting alike; line .02; 1,000 resamples of the 272 people and, for the codes, of the four networks):
1. Do the equal patterns leave less bias than the patterns as drawn, natural size?
2. Do the equal patterns, natural size, leave less bias than the contrastive codes?
Words, as in stage 384: LESS BIAS if the mean is .02 or more less and the interval is above 0; NO GAIN WORTH HAVING if the interval's upper end is below .02; CAN'T TELL otherwise. MORE BIAS is said if the interval lies below 0.

**Described:** the same with the usual adjustment, the reading (R2) of the 253, by family; all other sets. Also: the drawn spots read from the natural-size forms, with attempt A's reader.

**Checks.** The people are stage 384's in its order. The region codes give stage 384's bias within 5e-4 and the same studies within 1e-9. All numbers finite. A failed check stops the job.

**What cannot be concluded.** No network is trained. A gain here says that the scaling of the input matters for real measures; no gain says that the drawn spots, which sit in quiet tissue, are not like them.
