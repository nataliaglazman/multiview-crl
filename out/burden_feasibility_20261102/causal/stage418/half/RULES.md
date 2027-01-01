# Stage 418, moved ADNI scans: half as large a move, and a reader fitted on moved scans

Written 29 Dec 2026, about 08:12 GMT (frozen_at.txt has the time), before anything of it was computed. Asked for by the project's coordinator (relay of 08:05 GMT). Networks that exist, processor only, group numbers only.

**Known before (styleout/back/result.txt):** reader fitted on scans as they lie. R2 of the 253 measures on moved scans (up to 3 mm along and 3 degrees about each axis, T1 and FLAIR moved apart, the same size as in training): L2 .235, usual .257, attempt 24 (one copy) .282; on scans as they are .320, .266, .293.

1. **Half moves:** up to 1.5 mm (.75 voxel) and 1.5 degrees, new random numbers, same reading. Networks: L2, usual, autoencoder (three copies each), attempts 24 and 25, the task without the match, the autoencoder with the task (seed 42). Described.
2. **A reader fitted on moved scans:** the reading people's codes come from one moved copy of each scan, the 272 scored people's as before. Full moves (the saved codes) and half moves. **HOLDS WITH A FITTED READER** = L2 at least .015 above the usual network read in the same way, full moves, both scans, three copies, interval above 0 (1,000 draws of people and of the seeds). Else NOT SHOWN.
3. Described: own parts, faintest third; attempt 24 against both.
4. How far scans really lie apart: group numbers of stages 224 and 319, nothing new is registered.

**Limits said beforehand:** one moved copy per person fits the reader; more copies might help the larger-moving codes more.

**Added 29 Dec 2026, about 08:17 GMT, on the coordinator's word (relay of 08:13 GMT):** the limit on repeating the style job's readings was the script's own, not a rule; it was raised from 0.000001 to 0.00001 because the repeat differed by 0.0000014; no new reading had been seen. Beyond 0.00001 anywhere the job stops again.
