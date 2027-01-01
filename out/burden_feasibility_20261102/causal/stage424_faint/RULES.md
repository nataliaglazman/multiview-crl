# Add-on to stage 424: the faintest third of the measures, read from the codes of stages 404 and 424

Written before the script. Not a stage of its own: it has no number. Asked for by the "Recover the faint factors" thread. **Described only:** no pass line and no verdict; it changes no answer of stage 424.

**What.** The own part of the faintest third of the measures (the 64 in stage 418's saved list, `groups419.json`) and of all 253 (families alike, as in stage 418), read from T1, from FLAIR and from both scans. Own parts: stage 418's saved table `own.npz`, as it is. Codes, three copies each: T (contrastive, batch 64), S (batch 32), AE (stage 353's tuned autoencoder), and stage 424's T2 and AE2 if they were trained. The plain R2 of the 253 measures is given beside.

**How.** Stage 418's own reading function (`read_one` in `levels_real418.py`, taken from that file, held to its checksum, not written again), with stage 384's reader, folds and 272 people, on the products between people that stage 404's or stage 424's reading job saved. The middle of the three copies; 95% intervals with people and copies drawn again, as in stage 424 (`fair344.drawn`).

**Differences given, with intervals:** T - S, T - AE, C* - A*, and T2 - T and AE2 - AE if trained. C* is T2 if it was trained, else T; A* is AE2 if it was trained, else AE.

**Checks, before any number is believed.**
1. S, averaged over its three copies, both scans, must give stage 418's saved .075 (faintest third) and .112 (all 253) within .002 (saved to more digits in `saved418.json`). If not, the job prints these two readings and no other number, and says so.
2. The plain R2 of every code, both scans, must be the one in the reading job's `result.json` within .0001. If not, the job stops in the same way.

**Guesses, written before any run.** The faint-factors thread, 29 Dec 2026, 09:37 GMT: "it rises with the batch size, but by less than the fine-detail task brings (.075 to .101)". Mine: T - S in the faintest third is under .01.

**Limits.** The same 272 people have judged many tests. The own part still holds shared influences and measurement error. The faintest third was fixed by signal strength in the 2 mm scans, without any model.

**Running it.** One CPU job, 16 cores, a few minutes, after stage 424's reading job, on that job's folder; or on stage 404's folder alone (T, S, AE). Nothing is sent without Natalia's yes. Only group-level numbers leave the cluster, checked for subject IDs.
