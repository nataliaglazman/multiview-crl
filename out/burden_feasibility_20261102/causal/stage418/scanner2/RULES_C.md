# Stage 418: the scanner question, read again with the repaired reader (described only)

Written 29 Dec 2026, ~02:25 GMT. Nothing trained, no attempt counted, no verdict changed.

**Why.** RULES_S.md (point 3) and RULES_1MM.md (the table with the scanner taken out) used the reader stage 384 had already found wrong for this (its NOTES.md, "the repair"): once the scanner's columns are taken out of codes and measures, the usual leave-one-out error picks penalties that are far too small, and joined codes read R2 down to -5. Seen in the 1 mm job's table before this was written; the numbers of the S job were not looked at.
Those tables are void. This job replaces them. Point 4 of RULES_S.md (each protocol's average taken out) uses the normal reader and is not touched.

**What changes.** Only the reader: stage 384's repair (`repair384.py`). The columns (scanner, field strength, site, protocol, brain mask, age, sex) are part of the model without a penalty, and the leave-one-out errors count them. Same products between people, folds, drawn studies, measures, people. For the bias, the drawn treatments and outcomes get the same treatment.

**Reading, as in RULES_S.md:** the gain of local detail (512) over contrastive "stands" if at least half of it is left and its range is above 0; otherwise "may be the scanner". The gain before is that of the S job.

**Checks:** the 16 regions' reading repeats stage 384's repaired reading within .001; everything finite; on made-up people the reader equals `repair384.read`.
