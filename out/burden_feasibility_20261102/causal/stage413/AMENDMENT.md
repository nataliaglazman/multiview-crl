# Stage 413, amendment to part 1

Written 28 Dec 2026, 19:06 GMT, while the first pair trains and before any network of this stage is read. RULES.md stays as frozen; where the two differ, this file holds. Asked for by the project's assistant (relay of 19:05 GMT). Still ten networks, so inside Natalia's yes.

**Reason.** With 512 numbers the rival (the 512 loudest patterns, no network) already holds the spot (.46 from T1, .71 from FLAIR), so a pass there does not show that a network is needed. With 128 numbers both rivals are known to fail: the 128 loudest patterns read about 0, and stage 326's ten whole-brain networks with 128 numbers on scans as drawn read about 0. On the assistant's small drawn pictures with few factors and many patterns, turned-up pictures and 32 numbers read the faint disc at .90, and the 32 and 64 loudest patterns at -.03.

**Networks now.** Two at a time, as before.
- Seeds 6 and 7: 512 numbers, turned up and as drawn (as in RULES.md).
- Seeds 8, 9, 10: 512 numbers, turned up; beside them 128 numbers, turned up, seeds 6, 7, 8 (in this order), in place of the 512 as-drawn networks. The command differs only in the width.

**Questions now.**
1. Main question and gate for ADNI: unchanged, at least 3 of the 5 turned-up networks with 512 numbers.
2. "Is it the turning up?", at 512: two pairs only, so described, without a line.
3. New, with its own line: do all three turned-up networks with 128 numbers hold the spot (own part R2 .40 or more from T1 and from FLAIR, wide413.read, last checkpoint)? **YES: three of three. NO: anything else** (the number is given). Set beside: stage 326's ten as-drawn networks with 128 numbers and the 128 loudest patterns of the scans as drawn, both read again with wide413.read. Said with it: in stage 326 sulcal width is weakened to 40% (which leaves one loud factor less in the spot's way) and training was 50,000 steps, not 20,000; so the comparison is not a matched pair. If the 128 patterns or any of the ten networks reach .40 from both scans with this reader, the answer is given without the word that a network on turned-up scans needs fewer numbers.

Question 3 does not open or close part 2. Checks as in RULES.md, for the 128-number runs too.

**How the running script is stopped after seed 7.** run413.sh is not edited. An empty folder with the name of its next run (turned up, 512, seed 8) makes it end by its own check before it starts seed 8; run413b.sh then moves that folder aside and trains the rest.
