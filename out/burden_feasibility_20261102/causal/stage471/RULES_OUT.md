# Stage 471, second part: taking the scan's look out of the small-match codes afterwards, without labels

Natalia, 30 Dec 2026, 14:13:08 GMT: "let's do it", on the assistant's question 2 ("Can we remove scan style after adding small matches?"). Written after the first part was read and before anything here was computed. Saved networks, no training, lab PC.

**Method: stage 418's (`../stage418/RULES_styleout.md`), nothing tuned.** 500 training people, 3 changed copies of each scan (random brightness curve, then random move; new random numbers); per scan type, every direction in which a person's copies differ more than people do goes out (eigenvalue above 1).
One difference: only the training people whose scans are on this PC are used for the 500 and for the spread between people, not all 1,121 (number printed). Position and brightness are tested with stage 420's own random numbers.

**Codes:** `big`, `small`, `auto`, `one`, `plain` (first part's names), three copies each.

**Rules, for `big` (main) and `small`, the same words:**
- LOOK IS OUT: brightness reads at least .05 lower from the cleaned code than from the usual network `one` as it is, interval below 0, and position no higher than from `one` (point value).
- NOTHING LOST: the 253 measures' R2 falls by less than .010 and the interval lies above -.015.
Expected: both hold (fine-detail networks: .73 to .07, reading -.002).

**Described:** changed scans' effect on the reading; T1 or FLAIR alone; real movement and scanners (F, as in the first part), the step learned from made-up changes only; and, asked by the first part's result, how well a person's FLAIR code is found among 272 from the T1 code, by a ridge map fitted on the 710 training people of the reader, for every network.

**Gate:** `one` and `plain` cleaned here come out near stage 418's on the cluster (brightness -.001 and .009, R2 .263 and .247): within .03 for brightness, .005 for R2. **Not tested here:** bias left (fine-detail networks: unchanged within .001), own parts.
**Limits:** the step is taught the very kinds of change it is tested with. Brightness by a curve is not all of a scanner's look.
