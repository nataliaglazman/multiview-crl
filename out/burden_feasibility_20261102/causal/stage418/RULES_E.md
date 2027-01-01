# Stage 418, attempts D1 and D2 (three levels of detail), and the fresh draw of spots. Written before any of it was run.

Asked for by the project's coordinator (relay of 28 Dec 2026, 21:09 GMT). Two processor jobs, nothing trained. Known when this was written: attempts A (.345 / .854, T1 / FLAIR), C (.413 / .839). The real-measure check ("attempt D" in RULES_D2.md) is a different thing and is not read yet.

## Part 1: three levels, on the same scans, people and reader as attempts A and C

Equal-spread scan z (RULES.md, cut at 5), on the brain's voxels. Smoothing G inside the brain only: Gaussian of z times the mask, divided by the Gaussian of the mask. G1: 1 voxel (2 mm), G2: 2.5 voxels (5 mm). fine = z - G1 z, middle = G1 z - G2 z, coarse = G2 z. Each level gets its own equal spread again (mean and spread of the 1,121, same floor, no cut). The three stand side by side.
- D1: its 512 loudest patterns. D2: 512 numbers that predict the other scan's three levels (AMENDMENT.md's recipe).
- For each: HOLDS if .40 or more from T1 and from FLAIR; IN PART if from FLAIR only; NO otherwise. Second question: is T1 higher than attempt C's, interval above 0 (2,000 resamples of the 431)?
- Described: 64, 128, 256 numbers; the fine level alone (64 and 512 loudest, 512 that predict).
- Check: attempt C, made again here, reads within .001 of its first reading; shuffled amounts below .05 for D1 and D2.

## Part 2: the fresh draw

**Why.** On the first draw of spots five attempts were scored in this stage (A, B, C, D1, D2), after the networks of stages 355 and 364 and the layers and patterns of stage 409, always on the same 431 people. The best of several tries looks better than it is.

**Draw.** Stage 355's own program with new random numbers (seed 4181): 32 new places in white matter, a new shared amount for every person, balls of 8 mm, contrast of real lesions, the same people. Everything about a candidate (spread, patterns, prediction) is learned again on the new scans' 1,121 training people, by the same code, with nothing chosen again.

**Candidates, 512 numbers each:** A, C, D1, D2. A candidate is CONFIRMED if it reads .40 or more from T1 and from FLAIR. If the reader with labels (every voxel scaled alike) reads below .50 from T1 or FLAIR, this draw can't tell.
Beside them: the 512 loudest patterns of the scans as they are; 128 numbers of every candidate.
Stage 364's networks can't be used here: they never saw these spots.

**Two more draws, described only,** so that the method isn't tuned to 8 mm balls: 5 mm across (seed 4182) and 10 mm across (seed 4183). The same words are given; they confirm or reject nothing.

**Checks.** Stage 355's own gates (only voxels of the spots change, by the right amount; the 2 mm scans are the means of the 1 mm scans). At most 5 of the 32 new places lie within 5 mm of an old one, else it is said beside the result. Shuffled amounts below .05 for the candidates.

**What cannot be concluded.** The spots carry the same amount in T1 and FLAIR, by design. Same 431 people and same scanners. No network is trained.
