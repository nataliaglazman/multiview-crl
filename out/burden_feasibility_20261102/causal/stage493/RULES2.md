# Stage 493, part 2: the new network on 1 mm scans

Written 31 Dec 2026, after part 1's result and before anything of the training was made. Frozen before the job is sent: `frozen2_at.txt`.

**Asked for by Natalia, 31 Dec 2026.** "Yes run all three plus the 1mm networks", after having seen part 1's result (A 1 MM COPY WOULD KNOW NO MORE). Part 1's rules said that nothing is trained "before Natalia has seen this and says so".

**Approved:** one training (seed 42), one new cluster job, at most 9 hours of one graphics card. Copies 1 and 2 need another yes. No label and no scanner information is used in training.

**The network:** stage 276's (1 mm scans, five convolutions, 512 units, 20,000 steps, moves of up to 3 mm and 3 degrees) by stage 421's trainer, with stage 481's second task and its one answer layer for both scan types. No small matches. The numbers to say are part 1's set D, 356 a scan type, from the very 1 mm scan that the network is shown.
The numbers are worked out on the card by a faster program than part 1's (`run493.py`, `quick`). At its start the run compares the two on 16 real scans of 8 training people and ends if they differ by .01 of a number's spread or more.
**Its code is its answers**, as in stages 486 and 487: the finished 512 numbers, scaled over the 1,121 training people, through the network's own answer layer, mixed by the study's fixed turn. Nothing is applied after training.

## Known before writing (272 new people, seed 42)

| | agreement | reading |
|---|---|---|
| usual contrastive, 1 mm (276) | .644 | .276 |
| the numbers asked for at 1 mm (D, no network) | .651 | .318 |
| new network's answers, 2 mm (481, 486) | .641 | .307 |
| usual contrastive, 2 mm (333) | .599 | .268 |

At 2 mm the finished network said the numbers asked for almost perfectly: its answers scored as the numbers did (.307 and .308).

## Questions

Same 272 people, folds, 1,000 draws, reader and step as in stages 481 to 487.

**1. Main: does the new network hold at 1 mm, against the usual network at 1 mm?**
- (a) Agreement: **KEPT** if the interval lies above -.03; **LOWER** if at most -.03 with the interval below 0; else **CAN'T TELL**.
- (b) Reading: **READS MORE** if at least .015 more with the interval above 0; **NOT MORE** if under .015 with the interval's top under .03; else **CAN'T TELL**.

**2. Is it better than the same network at 2 mm?** Reading, answers at 1 mm minus answers at 2 mm, at the same agreement (the one that agrees less is taken along stage 474's step until it agrees as much). The words of 1b.

**What follows:**
- **IT HOLDS AT 1 MM** (1a KEPT and 1b READS MORE): the gain does not depend on 2 mm scans. With one copy the paper may say "in one 1 mm copy", no more.
  - and 2 READS MORE: 1 mm would be the better main network. That needs three copies: Natalia is asked.
  - and 2 NOT MORE or CAN'T TELL: the 2 mm network stays the paper's network.
- **IT DOES NOT HOLD AT 1 MM** (1a LOWER or 1b NOT MORE).
- **CAN'T TELL** (anything else).

**If Natalia says yes to copies 1 and 2**, both questions are asked again of the three copies together, each against its own seed, with stage 487's rules: people and copies both drawn again, and more (or lower) in all three copies.

**Described only:** the answers against the numbers asked for (what the training loses); the code itself; T1 alone and FLAIR alone; own parts and the faintest third; the reader used on the other scan type; the count of what is shared; the scanner's protocol; how well scans are matched.

## Gates (if one fails, nothing is read until it is explained)

1. The run differs from stage 276's run of its seed only in its task: same arguments, same held-out loss before training within .002 (the job's own check).
2. The answers made from the saved codes miss the asked numbers by what the training printed at its last step, within .005. The two answer layers are one.
3. What was scored before comes back within .002 of the table above.
4. A second program, which makes the answers by itself, agrees within .002 and in every word.
5. No output that leaves the cluster holds a row a person or a subject ID.
6. Pace (gate M): steps 500 to 1,000 give the pace. If the run can't finish within the 9 hours, it ends there and nothing more is trained. Known: on the lab PC's card 1.21 s a step (first 50 steps, noise scans, 19.7 GB) against .92 for the usual 1 mm network, which takes 1.12 s on the cluster's cards. 9 hours allow 1.57 s.
7. Stage 418's rule 6: a loss that is not finite, or fewer than half of the scans matched among 32 at step 2,000, ends the run.

## Plain explanations, named before the results

1. The 272 people have judged many stages, and the recipe was chosen on them at 2 mm. A 1 mm copy is no new test of the people.
2. One copy: luck in training is not measured here. At 2 mm the three copies differed by .003 in reading and .004 in agreement.
3. Part 1 already told how well the numbers asked for read. A copy that says them can't do much better or worse, so this training tests whether the 1 mm network learns them, not whether finer detail helps.

**Expected (mine):** agreement .650, reading .318. 1a KEPT 95%, 1b READS MORE 93%, question 2 NOT MORE 80%, CAN'T TELL 15%.

**Not tested here:** other studies, rescans, biomarkers, other draws of the filters.
