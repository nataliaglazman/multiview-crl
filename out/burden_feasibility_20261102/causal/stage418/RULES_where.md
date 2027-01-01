# Stage 418, where does contrastive beat the autoencoder?

Written 29 Dec 2026, about 07:15 GMT (frozen_at.txt has the time), before any of it was computed. Asked for by the project's coordinator (relay of 07:11 GMT). Saved readings and scans, no training, processor only, group numbers only.

**Prediction.** A match keeps a factor by how well the two scans agree on it, an autoencoder by how loud it is in the picture. Over the 253 measures, contrastive minus autoencoder goes UP with agreement at equal loudness and DOWN with loudness at equal agreement.

**For each of the 253 measures** (2 mm, scans as the networks get them)
1. **Loudness:** y the measure at spread 1, x_v the voxels, over the training people who have measures: sum over voxels of cov(x_v, y)^2 over the summed variance of all voxels; mean of T1's and FLAIR's; natural logarithm.
2. **Agreement:** R2 in the 272 new people of the usual reader with labels on ALL voxels of one scan at their own size (RULES_K.md's "whole scan, as they are", scanN, saved), from T1 and from FLAIR, negative values 0; square root of the product. Described beside it: the same from the voxels at equal spread (scaneqN) and from the 512 loudest patterns (asN), because the first and the third are themselves tied to loudness.
3. **Edge:** R2 of the usual contrastive network minus R2 of the autoencoder, mean of three pairs. Main: one scan at a time, mean of T1 and FLAIR. Second: both scans.

**Test:** straight-line fit over the 253 measures (each counts once) of the edge on agreement and log loudness, both at spread 1. Intervals: the 1,000 resamples of the 272 people used everywhere, agreement and edge worked out again in each; loudness stays.
- **HOLDS:** main version, slope of agreement above 0 and slope of loudness below 0, both 95% intervals without 0. **HALF:** only one. **FAILS:** otherwise.

**Described:** the same fit for each network's own R2; correlation of agreement and log loudness; the edge in thirds of agreement by thirds of loudness, with counts; the fit within each kind of measure; L2 minus the autoencoder with the task (the copies that are there).

**Limits said beforehand.** The measures overlap (sides, neighbours, head size), so 253 is not 253 independent points, and the interval covers people, not measures. Agreement here is how well each scan alone shows a measure, not how alike the two answers are. A measure's own noise lowers agreement and both networks' R2. The direction of the lead in some inner structures was known; the fit was not looked at.
