# Stage 369: hippocampus check (one CPU job, no training)

**RULES FROZEN 27 Dec 2026, 09:16 GMT.** `RULES.md`, 7,821 bytes, sha256 `f41d0ab8e03e4b2a6543c08b9a468bd4e7f854e435f1490e95d3cfc28c80ca58`, word for word the text of the project's assistant (same checksum). Before this only the following was looked at; no
difference between groups, no part of V by group and no reading by group.

- **Can it be done as written? Yes.** Stage 360's fifteen code files, tables and programs are on the cluster with their checksums. APOE4 (given age and sex): 792 people, 320 carriers. Amyloid (given age, sex, APOE4): 642 people, 261 positive. Beside:
  dementia 512 (72), older 792 (396).
- **The paper's usual curved reader** is `score305.predict_blocks` with `plain317.block_kernel` and stage 260's wide grid, as stages 330 and 333 used it: a straight line first, then a kernel on what is left (one kernel on all units, or the mean of one kernel per
  block of 32 units), every setting chosen by leaving out one learning person at a time.
- **Stage 353's tuned autoencoder** (step 40,000, seeds 42, 1, 2) has the same people in the same order (the ID arrays have the same checksums), so it is shown.

## Choices the rules leave open (made before the job, 27 Dec 2026)

- **Straight line:** scale and 128 main components from the learning people only (the 64 plain patterns are used as they are). Stage 360's eight penalties, chosen by leaving out one learning person at a time.
- **Curved reader:** widths 1/16 to 4 (seven, doubling), penalties .001 to 100, straight-line penalties .001 to 100,000 (17); blocks of 32 units for every code (32 blocks with both scans side by side), of 64 for the plain patterns. This is stage 260's wide grid, unchanged.
- **Splits:** ten, `default_rng([369, 0, split])`; the ten readings of a person are averaged. The reader is picked by the mean R2 of the three runs over all 982 people; for the other eleven measures the same way, measure by measure.
- **Noisy copy:** the squared correlation is that of the averaged reading, among the people of the comparison, for each run. Its d is what such noise gives on average (worked out, not drawn), so that the luck of one draw of noise doesn't count. In the draws the noise is new
  each time, the same for every code.
- **Found:** 199 shuffles, as stage 360. Draws of 400 without anyone twice, `default_rng([369, 1, comparison, draw])`; shuffled groups `[369, 2, ...]`, either direction counts there, and check 3 holds for each run by itself.
- **Intervals:** all 982 people drawn again, `default_rng([369, 3, i])`; the lines for the three parts are fitted again each time, the readings are not learned again. So the intervals hold the doubt from people, not from training runs.
- **d:** the spread left within the groups after the straight line on what is adjusted for (n minus the number of terms).
- **People no network was trained on:** too few for draws of 400, so shares and d with intervals only.
- **Second count (`count369.py`):** own code for the volume, the parts, both readers and an ordinary t test in place of the shuffles. It takes the same splits, the same people in each draw and the same noise; with other draws, chance alone would often pass .03.

## Submitted 27 Dec 2026, 09:45 GMT: `burden-s369` (hip369.py b1870721451f, count369.py 50e4b5f72e3a, 085963ca7c3f job369.sh)

## Tests before the job (check 6: passes)

- `test369.py pieces`: the found test is stage 360's on one number, the straight line gives stage 360's numbers when handed its components, the curved reader gives the numbers of the call stages 330 and 333 make, the parts add up, the noise gives the wanted correlation.
- `test369.py worlds`, 20 small worlds of each kind (straight line, 200 draws). Volume held evenly: "special" 20 of 20, "held but buried" for 38 of 40 codes, "partly" for 2. Only the shared part held: "special" 20 of 20, "not held" 40 of 40.
  Difference in the shared part: "not special" 19 of 20, "mixed" once.
- `trial.txt`, the whole program and the second count on one world of each kind: all three right; the second count within .0001 (d, shares) and .011 (found). **First judged as failed, by my test and not by the program:** in the third world my test also asked for check 4, which
  failed there (the noisy copies find the small made-up difference in .53 to .63 of draws). That world has a known answer to question 1 only, so the test no longer asks for check 4 there. The program was not changed.
- **A warning seen there, before any real number:** V can be found in .98 of draws while a noisy copy with a squared correlation of .4 is found in only .55. So check 4 may fail on the real people too, and then there is no verdict.

## Amendment, 27 Dec 2026, 09:56 GMT, while the job was still running

`AMENDMENT.md`, sha256 `34920013668ad327a1cdab6ffe782ca48e176ca86a9018e78490f4ef6b88d01f`: the text of the project's assistant, word for word. `RULES.md` stays as frozen. **No result of this job had been opened:** I had seen only its progress and the headcounts printed while loading (people, APOE4 carriers, amyloid, diagnosis).
`amend369.py` (8f760ba75f07) reads it from result.json; written now and tried on the made-up worlds.

## Result (job 09:45 to 10:08 GMT, one start; read 27 Dec 2026, 10:10 GMT; `out/rule.txt`, `out/count.txt`, `out/result.json`, `amend369.py`)

**Question 1: MIXED. Question 2: HELD BUT BURIED, for both codes, by the amendment.** So by the table: the shares are reported and no explanation is claimed. The paper's explanation (the codes miss the differences because they don't hold the hippocampus's own part) is not supported.

**Checks.** 1, 2 (V found in .989 and .987), 3 (.046 to .053), 5 (4e-16), 6 and 7 (d, shares and R2 equal to .0001, found within .015) pass. **Check 4 fails, alone:** the noisy copies find the differences in .774 / .635 (whole brain, APOE4 / amyloid) and .837 / .703
(regions). Under the frozen rules alone there would be no verdict. The amendment counts; read without check 4, the frozen rule for question 2 gives the same words.

**Question 1, shares of the difference in volume [95%]**

| | people | V: d | rest | neighbours | own | own and neighbours |
|---|---|---|---|---|---|---|
| APOE4 | 792 (320 carriers) | .381 [.227, .537] | .41 [.20, .62] | .37 [.21, .58] | .22 [.00, .39] | .59 [.38, .80] |
| amyloid | 642 (261 with) | .407 [.215, .594] | .61 [.35, .99] | .20 [-.03, .43] | .19 [-.12, .43] | .39 [.01, .65] |

APOE4 alone would pass as special to the hippocampus and its neighbours; amyloid doesn't.

**Question 2** (both codes: the curved reader; mean of three runs)

| | R2 of V | comparison | reading: d | found | noisy copy: d | found | gap in d | reading's d / copy's | whole code found |
|---|---|---|---|---|---|---|---|---|---|
| whole brain, 2 mm, T1 | .547 | APOE4 | .250 [.101, .395] | .730 | .266 [.160, .371] | .774 | +.017 [-.084, +.117] | .94 | .144 |
| | | amyloid | .298 [.113, .489] | .748 | .279 [.149, .406] | .635 | -.019 [-.158, +.124] | 1.07 | .019 |
| 16 regions, 1 mm, both scans | .612 | APOE4 | .293 [.139, .441] | .884 | .286 [.171, .401] | .837 | -.007 [-.103, +.083] | 1.03 | .231 |
| | | amyloid | .353 [.163, .541] | .919 | .301 [.162, .438] | .703 | -.052 [-.184, +.082] | 1.17 | .236 |

**What the codes hold** (R2 in people left out, curved reader): own .020 [.002, .035] whole brain, .072 [.042, .102] regions; own and neighbours together .166 [.107, .218] and .243 [.188, .293].

**Beside, no verdict**
- Every trained code's reading of V finds the differences far more often than the whole code: .40 to .90 against .06 to .27 (APOE4), .74 to .94 against .01 to .24 (amyloid). Autoencoders' readings find APOE4 less often (.40 to .70) than contrastive ones (.71 to .90); amyloid alike.
- A reading learned on *own* finds APOE4 in .141 (whole brain) and .617 (regions). It finds amyloid in .000 and .014.
- People no network was trained on (219 and 175): the same picture, wide intervals (gaps -.10 to +.06, all across 0).

**What to be careful with (seen after the result, no rule)**
- **"Held" means that the reading shows the group difference, not that the code holds the hippocampus's own part.** It holds almost none of it. The reading gets the difference from what goes with the volume: the rest of the brain and the neighbours.
- A reading can show a group difference in a measure it hardly reads. Occipital thickness: R2 .11 (whole brain), yet its reading finds dementia in 1.00 of draws, a noisy copy in .23; entorhinal thickness: R2 .32, amyloid found in .72, noisy copy .42.
  For dementia and age most readings show a larger difference than the noisy copy. So such a reading says "these groups differ", not surely "in this measure".
- The gaps are not precise: the reading's d could be as much as .12 below the copy's .27 (whole brain, APOE4).
- V's own part of the difference is itself unsure (.00 to .39; -.12 to .43).

**Against the expectation:** wrong on both. Expected: more than half special, "not held", readings found in .20 to .60. Found: .22 and .19 own, .39 and .59 with the neighbours, readings found in .73 to .92.
