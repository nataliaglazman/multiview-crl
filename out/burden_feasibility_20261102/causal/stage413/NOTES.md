# Stage 413: turned-up scans with a wider code, simulated brains

Rules: `RULES.md`, `AMENDMENT.md` (the 128-number code). Ran 28 Dec 19:07 to 29 Dec about 06:00 GMT on the lab PC. Table by step: `steps.txt` (made by `table413.py`, written after the rules); full readings: `read.txt`.

**Main question: DOES NOT PASS.** At step 20,000 0 of 4 turned-up networks with 512 numbers hold the spot (.40 from T1 and FLAIR needed): T1 .09 to .14, FLAIR .42 to .50. Three misses decided it, so the fifth pair was not trained (coordinator's note, 29 Dec 04:27 GMT). Part 2 (ADNI) stays closed.
**128 numbers: NO**, 0 of 2: .10 to .11 / .30 to .38.
**Is it the turning up? Not answered by its rule:** five pairs needed, only two as-drawn networks were trained. In both pairs turned up reads more at the end (T1 .12 against .00).

**Described, not in the rules: the spot is learned early, then lost.** Turned up, 512 numbers, best early step (2,000 or 4,000): T1 .41 to .48 with FLAIR .58 to .65, in four of four networks above .40 from both scans; it falls at every later step read. As drawn it never reaches .40 from T1 (.19 to .25 early, 0 from step 12,000). Choosing the step on these readings is hindsight; the held-out loss was not used to choose.
**No network:** the 512 loudest patterns of the scans as drawn read .46 / .71, about as much as the best network at its best step.

Limits: one simulated recipe, a big spot by design; the same 1,000 new people for every step and network.
**"Lost" means: from the code, by this reader, on 1,000 new people.** At step 20,000 more is left elsewhere: the layer before the code reads .21 to .31 from T1 (turned up), and the reader fitted on the 2,000 training people .24 to .31, against .09 to .14. As drawn, seed 7's layer before the code still reads .41 / .71 while its code reads .00 / .24; seed 6's reads nothing from T1.
**The match gets better while the spot goes** (`match_steps.txt`, `match413.py`; described, asked for by the coordinator 29 Dec 06:09 GMT). Four turned-up networks with 512 numbers, 1,000 new people, steps 2,000 / 4,000 / 20,000: held-out loss .131 / .093 / .043, right partner of all 1,000 .857 / .909 / .961, spot from T1 .42 / .43 / .12. The held-out loss falls at every step shown in all eight networks. So the held-out loss would pick the step where the spot reads worst. Together, not cause.
