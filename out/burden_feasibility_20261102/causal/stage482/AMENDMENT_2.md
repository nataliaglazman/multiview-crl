# Stage 482, second amendment: gate 2 failed on the PC, and why

Written 31 Dec 2026, after the run on the PC and before its answer was read. **Known when written:** the three graph scores that the job's log prints for the second program (g .690, c42 .594, e42 .542), and that every other gate passed. No interval, no word, no marker number of g.

**What failed.** Gate 2 asks that c42 and e42, made again, give stage 433's saved pieces within 1e-6. The largest difference was .35, in one kind of piece only: marker readings with the scanner settings taken out (levels "settings" and "both"; blood markers and NfL). Everything else agrees within 4.2e-12: graph scores, seven measures, marker nodes, marker readings as they are, beyond age and sex, with site out, and all 525 link tests. Stage 434's numbers agree within 1.7e-8.

**Why.** Before scanner settings are taken out, `bio433.steady` drops label columns one at a time, "the one whose going lowers that weight most". Several columns tie: their weights differ by less than 4e-15. The last digit then decides, and this PC's processor decides otherwise than the cluster's. The networks play no part: the *measured* marker values, after the labels are out, differ in the same way for c42 and e42.

**Proof** (`tie482.py`, `tie482_nfl.py`): taking tied columns in another order gives the cluster's saved values within 1.2e-14 (blood, "settings") and 6.8e-15 (blood, "both"). For NfL, "both", all 35,990 sets of three columns were tried; exactly one gives the cluster's values, and it is one that the rule allows.

**What changes**

1. Gate 2 now holds for every piece that a word or a table of this stage uses: within 1e-6 (`gate2pc.py`; the first `control.json` is kept as `control_first.json`).
2. The marker readings of the levels "settings" and "both" are **not read** for g. The rules never used them. Question B2's second reading, with site and settings out, uses the link tests, which do not go through this step and came out again within 2e-15.
3. The answer program and the rules stay as frozen.

**For stage 433:** its side tables with scanner settings out hang on the same coin toss. Its R2 there moves by up to .009 for one network and one marker (NfL, T1). None of its verdicts uses them, as far as this stage can see; to be checked before those rows are ever quoted.
