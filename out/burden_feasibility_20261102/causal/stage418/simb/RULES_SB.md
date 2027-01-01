# Stage 418: the check without labels on the paper's simulated codes

Written 29 Dec 2026, about 04:46 GMT, before any number of it was computed; asked for by the project's coordinator (relay of 04:16 GMT). Lab PC, processors only, nothing trained. The people's true factors are used only in the last step, to compare.

**Known beforehand.** Which codes are complete, and what they miss, is known from stages 302, 351, 373, 378 and 379. Earlier checks without labels failed on them (volume 25 of 67 caught with 1 of 33 complete codes flagged; shared leftover errors 67 with 33). The line .05 is the coordinator's and is not moved after the result.

**Codes.** The 100 codes of 8 units on the main made-up world (stages 373, 378): 33 complete, 67 not, by stage 96's curved reading in both scan types. Stage 302's 20 codes of 11 units that miss the faint spot, and stage 351's ten (H11) that hold everything with a stronger spot, each on its own world. People: the 1,000 test people of each world, whom no network was trained on.

**The scan's own numbers.** For each scan type 256 local-detail and 256 three-level patterns, the loudest, learned without labels on the world's 2,000 training people (local418.seven, levels418.levels, as on ADNI), each at spread 1 over the training people.

**Reading, each code, T1 to FLAIR and FLAIR to T1.** Five parts (stage 96's FOLDS). In each training part:
(i) the OTHER scan's 512 numbers from the code by stage 96's curved reader (kernel ridge, its grid of penalties and widths, three inner parts, one choice for all 512);
(ii) what (i) leaves unsaid, from the own scan's 512 numbers by ridge. What is left is taken from predictions for people outside the fit (five inner parts at the chosen setting). The penalty is chosen for each number by leave-one-out, 1 to 1,000,000 in half steps of ten, or none of it.
R2 on the left-out people, mean over the 512 numbers. **Gain** = R2 of (i)+(ii) minus R2 of (i). **Missing share** = gain / R2 of (i)+(ii). Intervals: 1,000 draws of people.

**Flagged:** share .05 or more in at least one direction, with the whole interval of that direction's gain above 0.

**The check works on the 100 codes if** at least 80% of the 67 incomplete codes are flagged (54) AND at least 80% of the 33 complete codes are cleared (27). If it fails, both numbers are said.
**Safety, one-sided:** with another person's numbers in (ii) (fit and read), the share stays below .0125 for every code and direction; otherwise CAN'T TELL.

**Without a line, described:** of the 120 pairs (one complete, one incomplete code of the same training group) how many are ranked right by the larger of the two shares (stage 378's best: 114); the same for the 20 codes against the ten (200 pairs); all 2,211 pairs. The 20 and ten are also given as flagged and cleared; their worlds differ in more than the spot's strength. Share against the worst own part, one plot (worst combination of own parts for the 100, the spot for the 30).

**Limits.** The check only sees what both scans show in these 1,024 patterns. If curved content is held by the code but not read by (i), it counts as missing. A faint factor that hardly moves these patterns can't be found. Codes of one group share people and a recipe: the counts are no independent repeats.
