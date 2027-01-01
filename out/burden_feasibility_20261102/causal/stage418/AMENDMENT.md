# Stage 418, amendment 1: a second question, counted as its own attempt (C). Written while the first job runs, before any of its readings was seen.

Asked for by the project's coordinator (relay of 28 Dec 2026, 20:58 GMT). Processor only, nothing trained. People, scans, equal spread and reader as in RULES.md.

**Attempt C: a straight-line code that predicts the other scan, every voxel at equal spread.** S: the 1,121 training people's numbers on all patterns of the source scan (equal spread, natural size). T: the same for the other scan. U, s, V = svd(S). Penalty l: 15 steps from 1e-5 to 1e2 times s1^2, the one with the smallest leave-one-out error, residual (T - U h U'T) / (1 - sum(U^2 h) - 1/n), h = s^2 / (s^2 + l). W = V diag(s / (s^2 + l)) U'T. Directions: right singular vectors of S W. A person's code: own numbers x W x the first k directions. T1's code comes from T1 only, FLAIR's from FLAIR only.

- Question: with 512 numbers, HOLDS if .40 or more from T1 and from FLAIR; IN PART if from FLAIR only; NO otherwise.
- Described: 64, 128 and 256 numbers; the difference to attempt A's 512 loudest patterns with its 95% interval (2,000 resamples of the 431); the chosen penalties.
- Control, described: 512 numbers with the partners shuffled when W is learned (seed 418).

Checks: RULES.md's 1 and 2 passed in the first job; this job's own 512 loudest patterns of the equal-spread scans read within .001 of the first job's; with shuffled amounts the question's arm reads below .05.

Kept on the cluster, not brought out: mean, spread and patterns of the equal-spread scans (`adni/stage418b/maps_t1.npz`, `maps_flair.npz`).
