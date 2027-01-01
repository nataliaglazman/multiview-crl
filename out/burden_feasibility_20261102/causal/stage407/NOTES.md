# Stage 407: a check that changes the scan (no training)

Asked for by Natalia, 28 Dec 2026 15:58:58 GMT ("Yes, try the check"). Number claimed 28 Dec 2026 16:01 GMT.

Rules: `RULES.md` (with three dated additions). Checksums and times: `FROZEN.txt`. Simulated brains only, no training. Nothing committed.

## Result (28 Dec 2026, 17:36 GMT)

**Part 1 fails by its rule. Part 1b (with the spot as an eighth factor) passes.**

| | incomplete codes flagged | complete codes not flagged | needed |
|---|---|---|---|
| Part 1, 100 codes, "main" (the verdict) | 67 of 67 | **15 of 33** | 54 and 27 |
| Part 1, "exact" (described) | 67 of 67 | 19 of 33 | |
| Part 1, "simple" (described) | 67 of 67 | 16 of 33 | |
| Part 1b, 30 codes, "main" (the verdict) | 20 of 20 | 10 of 10 | 16 and 8 |

- All 10 untrained networks are flagged.
- **Why part 1 fails.** The check predicts what a straight-line reader finds, and does so closely: worst mixture off by .028 on average ("main") and .019 ("exact"), r .995 and .996. The verdict "complete" comes from the paper's curved (kernel) reader.
  15 of the 33 complete codes read under .40 with straight lines too. All 15 are among the 18 that "main" flags wrongly.
- **Ranking, without a line (described; it can't rescue the verdict).** "main" puts a complete code above an incomplete one in 99.6% of pairs, and in 118 of 120 pairs within one training method. The straight-line reading, which needs the factors, does the same (99.6%, 118 of 120).
  Highest incomplete code .24 (main), lowest complete .10. The .40 line was the only one tried; a line picked now would be fitted to these codes.
- "main" gives brain up to about one share too much for some codes (largest error .99); "exact" does not (largest error of any share .17).
- Left-right is predicted about .08 off in all versions.
- The weakest factor is named rightly in 82% of incomplete code-scan pairs (main), 90% (exact).
- **Part 1b.** The spot's own share: predicted .00, read -.00 in the 20; predicted .79, read .79 in the 10. With the seven factors alone 11 of the 20 are flagged, not "about none" as expected: the straight-line reading of the seven's worst mixture is also under .40 in 10 of them.
  The two banks differ in the spot's strength, size, place and link to brain, so this is an easy split: every incomplete code misses the spot wholly.
- **What "complete" means for the 30** (question in the relay of 16:21 GMT; corrected 28 Dec, my first report had it wrong): the same curved reader and the same rule as for the 100, over eight own parts. The worst mixture of the eight and the worst mixture of ventricle and burden must read at least .40 in both scans
  (stage 278's `tally.py`, `one`). Checked: this gives the saved verdict in 30 of 30. In these 30 it agrees with "the spot alone reads at least .40", because all of them pass the seven others.

## How it ran

- 150 people first; the halves of the practice differed by .140 in own shares, so 300 (`more407.py`). With 300 they still differ by .12 (practice) and .099 (the 100 codes), .03 in the worst mixture.
- First check: scans 0, zero move 0, residual .0078 (rounding, see RULES.md); practice codes change by at most .0007% of the spread.
- Part 1's 100 codes were made in two calls of 50. The card was used from 17:03:08 to 17:34:58 GMT, 32 minutes, past the first limit of 25 and within the later one of 17:45. I took the 25-minute stop off the second call while it ran.
- `card407c.log` says "STOPPED" for lines 51 to 100 because of that; the call itself went on and finished (`50 networks` in the same log).
- `check407.py` was not changed. `check407_spot.py`: the eight factors. `draw_spot407.py`: the two later banks. `lists.npz`: the three numbers per code, no names.
- Pictures: `/data/natalia/stage407/`, about 60 GB, can be drawn again (the `out*` folders without 300 are the first 150 people, copied into the others).

## Second round (28 Dec 2026, read 18:49 GMT): question A FAILS, question B PASSES

Rules `RULES-2.md` (17:49), scripts fingerprinted 17:54, predictions 18:44:55, before any grade or reading of these networks. Table and list without names: `score2.txt`. Groups a (52) and b (25) decide; c (55) is described.

| | flagged, of those under the line | wrongly flagged, of the others | needed |
|---|---|---|---|
| **A: straight-line reading, line .40** | 38 of 38 | **9 of 39** (6 with "exact") | at least 80% each way: at most 7 wrong |
| **B: the paper's grade, line .20** | 37 of 37 | 0 of 40 | 30 of 37; at most 8 wrong |
| c, A (described) | 23 of 23 | 2 of 32 | |
| c, B (described) | 20 of 20 | 0 of 35 | |

- **Why A fails.** "main" reads the worst share a little low (-.023 on average; off by .045, largest .18, r .996). The nine wrongly flagged networks all sit near the line: they read .40 to .46 and are predicted at .35 to just under .40. "exact" is off by .028, with hardly any bias, and would have cleared 33 of 39; it was described only and does not rescue A.
- **Own shares** are off by .061 with "main" (largest .48), .041 with "exact" (largest .16). In group c "main" gives brain up to 2.0 shares too much; "exact" is at most .23 off.
- **Ranking:** every complete network above every incomplete one, "main", "exact" and the straight-line reading alike, in a and b and over all 132.
- **How far B goes.** Highest incomplete network .15 (.10 in a and b), lowest complete .23: nothing falls near the line. New networks, but the same simulated people and mostly the same training methods as the first 100. All 25 autoencoders are incomplete, so they test only one side.
- The codes equal the graded ones for the 102 networks with a saved bundle (furthest 7e-07 of a spread); 30 have none.
- Card 18:31:02 to 18:44:35 GMT, 13.5 minutes. `truth2.json` was made after the fingerprint (75 complete, 57 not, as counted beforehand). `check407.py` unchanged.
