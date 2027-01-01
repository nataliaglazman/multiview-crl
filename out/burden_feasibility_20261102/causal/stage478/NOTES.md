# Stage 478: notes

- **Approved.** Natalia, 30 Dec 2026, 18:30 GMT: "Run all four", on the question "Shall I run all four: experiment 2 on the lab PC; one GPU export of at most an hour and one scoring job on the cluster for experiment 3; one processor job on the cluster for experiment 4; and for experiment 1 a processor job that checks the targets, at most ten training runs on the cluster (12 GPU hours at most), and the processor jobs that read them?". For this stage: the agreement check on the lab PC. The rules (`RULES.md`, checksum in `written_at.txt`) are frozen from here on.
- **30 Dec, 19:07 GMT, no result opened yet:** all gates of `agree478.py` pass. The recount stopped after 25 of 84 parts because the quick routine for singular values did not converge on one matrix; it now falls back on the slow routine there (same decomposition). The parts already counted are kept.
- **RESULT (30 Dec, 19:24 GMT). All gates pass; the second program agrees on every word (largest distance 1.2e-08, `results/recount.json`). Opened only after that (`results/answer.txt`).** 272 new people, three copies, 2 mm.

| | agreement of the T1 and FLAIR codes | 253 measures | brightness | position | 253 measures, moved scans |
|---|---|---|---|---|---|
| usual contrastive | .605 | .266 | .605 | .260 | .257 |
| + LD | .346 | .320 | .734 | .682 | .235 |
| + LD, NP | .346 | .316 | .044 | -.001 | .244 |
| + LD, NP, one trip | .659 | .295 | -.006 | -.008 | .235 |
| usual, NP | .602 | .265 | -.009 | -.008 | .258 |
| usual, NP, one trip | .675 | .251 | -.005 | -.007 | .245 |
| + RC (other scan) | .428 | .311 | .685 | .025 | .299 |
| + RC, NP | .426 | .307 | .011 | .000 | .295 |
| + RC, NP, one trip | .712 | .278 | -.012 | -.006 | .268 |
| + RC (own scan), NP | .433 | .316 | .013 | -.005 | .306 |
| + RC (own scan), NP, one trip | .748 | .293 | -.012 | -.008 | .285 |
| autoencoder | .392 | .247 | .364 | -.007 | .242 |
| autoencoder + LD | .189 | .310 | .722 | .729 | .233 |
| autoencoder + LD, NP | .187 | .306 | .093 | .003 | .229 |
| untrained | .091 | .139 | .195 | .571 | .109 |

  1. **After LD and NP the two codes agree LESS than the usual network's: -.259 [-.268, -.249].** RC: -.179 [-.191, -.167]. LOWER, both.
  2. **NP does not change the agreement: +.001 [-.001, +.003]** (RC -.002 [-.004, -.001]). ABOUT THE SAME, both.
  3. **With one trip of the alignment step after NP, LD meets both conditions: YES.** Agreement +.054 [+.045, +.064] above the usual network, reading +.029 [+.021, +.039], brightness -.611, position -.008 against .260. For RC (other scan) NO: its reading is then only +.012 [-.001, +.027]. Described: RC (own scan) YES (+.143; +.027 [+.016, +.037]); autoencoder + LD NO (agreement -.092).
  Described: given the same two steps the usual network agrees at .675 and reads .251, so LD agrees .015 less [-.027, -.004] and reads .044 more [+.035, +.054]. On moved scans LD reads .023 less than the usual network [-.047, +.001], after NP .014 less [-.038, +.007]; **RC reads more there: +.041 [+.031, +.053], own scan +.052 [+.043, +.062].**
  Limits: agreement is easy to raise (an untrained network reaches .65 after the same two steps while reading .127), so it is only quoted beside the reading. NP is taught the kinds of change it is tested with.
- **For the draft (rules, case "Question 1 LOWER, question 3 YES"), nothing changed yet, Natalia decides:** without the alignment step Section 6 may not say that both conditions are restored. Either (a) add the step: "Projection removes the sensitivity to the simulated changes, but the two representations of a participant agree less than those of InfoNCE (R² = 0.35 against 0.61). A linear map between the views, fitted without labels, restores the agreement (0.66) at a mean R² of 0.295."; or (b) leave it out: title of Section 6 "Restoring Sufficiency and Reducing Sensitivity to Appearance", "improve on both conditions" becomes "encode more of the shared variation and are less sensitive to simulated changes in appearance", and in the Limitations "By the definition z1 = z2 the repaired representations are less invariant than those of InfoNCE (0.35 against 0.61)." **Correction to `RULES.md` ("The draft doesn't say so"): the draft does say it,** in Section 6.2, "Remaining sensitivity": .24 against .26 on displaced scans, .30 against .26 if the probe is fitted on displaced scans as well. Only "and the projection does not change this" could be added (here -.014 [-.038, +.007] after NP; the gap before it, -.023 [-.047, +.001], includes 0). Table 5: three copies in every row, a column for agreement, and autoencoder + LD's position (.73).
- **Cleared (30 Dec, 19:26 GMT):** the person-level codes (`/data/natalia/stage478/local`), the trial counts and the three copied networks are deleted. In `parts` the two tables with a number for each person are taken out. Draws of group numbers (`parts`, `recount`) and logs stay.
