# Stage 503: does blending people stop the second question from being learned by heart?

Written 31 Dec 2026, before this network existed. The time of freezing is in `frozen_at.txt`.

**Asked for by Natalia, 31 Dec 2026.** "Can you think of other methods?" and then "Yes", on: "Testing my first choice means training one network at 2 mm, which should take a bit over an hour on one cluster graphics card. Shall I train that one network on the cluster: contrastive, also predicting the other scan, with people blended during training?"

**Approved:** one training (2 mm, seed 42) and its scoring at the end of the same job. Nothing else.

**Why.** On vectors, a network that must also predict the other view keeps all seven weak factors and none of what only one view shows (draft, Section 5.1). On brain scans (stage 418, attempt 24: say the OTHER scan's fine detail) it only half worked: 1,121 training people were learned by heart. In new people its answers were worse than guessing the average (error 1.06 and 1.15, where 1 is the average), and the lowest error came early (.85 and .86 at step 2,500). What it did keep out is style: the position of the head is read at .06 from its codes (usual .42, own-scan detail .68).

**The network** = attempt 24 with one change: the second question is asked only about **blends of two people**. Each step draws one share (uniform between 0 and 1) and one ring of partners in the batch, so nobody is their own partner. Person and partner are blended alike in T1 and in FLAIR (after the match's random moves). Each blended scan goes through its own network, and its code must say the 256 fine-detail patterns of the blended scan of the other type. Same detail, layers, weight (4), batches, moves, 20,000 steps; the last step counts.

Two choices, made before training:
1. **The match itself is not blended.** Blending in the match (i-Mix) cut learning by heart twice, but it cost agreement in new people (stage 201: .81 to about .70) and readings (stage 416, four regions: -.034 [-.045, -.023]).
2. **The answer is the blended scan's own detail**, not the blend of the two people's answers. Design check on this PC, straight lines only (`blend_check.py`, `blend_check.log`; 400 training and 200 new people): in new people one general line fits both kinds of answer equally well (.15 to .22), but at an even blend only .65 to .76 of the blended scan's own detail can be put together from the two people's stored answers. The other kind could be recalled completely.

## Known before writing (seed 42, 272 new people)

| | reading, 253 measures | agreement | error of the second question in other people, T1's and FLAIR's code | brightness read | position read |
|---|---|---|---|---|---|
| usual contrastive (333) | .268 | .599 | - | .586 | .422 |
| attempt 24, the other scan's detail | .293 | .187 | 1.058, 1.150 | .620 | .057 |
| LD, own detail (the draft's) | .323 | .344 | - | .735 | .684 |
| attempt 25, shared part of its own detail | .319 | .392 | - | .712 | .691 |
| stage 481's network (random filters, the pairs choose), code; its answers | .321; .307 | .512; .641 | - | - | - |

## Questions

**1. Is it still learned by heart?** The error of the second question on 128 people outside the training people, unmoved normal scans, at step 20,000, as the trainer prints it (1 = no better than their average).
- **NO LONGER BY HEART:** at most .86 for both codes (attempt 24 at its best step). **LESS BY HEART:** both at least .10 below attempt 24's (at most .958 and 1.050). Else **STILL BY HEART**.

**2. Does it read more?** Mean R2 of the 253 measures, both scans, intervals over 1,000 draws of the 272 people.
- (a) against attempt 24: **BETTER** if at least .015 more with the interval above 0; **WORSE** if more than .005 less with the interval below 0; **NO WORSE** if at most .005 less with the lower end above -.015; else **CAN'T TELL**.
- (b) against the usual network: **READS MORE** if at least .015 more with the interval above 0; **NOT MORE** if under .015 with the interval's top under .03; else **CAN'T TELL**.

**3. Do T1 and FLAIR agree as well as in the usual network?** **KEPT** if the interval lies above -.03; **LOWER** if at most -.03 with the interval below 0; else **CAN'T TELL**.

**4. Is asking about the other scan as good as asking about its own (LD)?** Reading, both after as much of stage 474's step as brings them to the usual network's agreement: the words of 2a, or **OUT OF REACH** if one of them does not get there.

**What follows:**
- **IT WORKS:** 1 is NO LONGER or LESS, 2b READS MORE, and 4 BETTER or NO WORSE. Then Natalia is asked about two more copies.
- **HALF WAY:** 2b READS MORE, but not the rest.
- **IT DOESN'T WORK:** 2b NOT MORE.
- **CAN'T TELL:** anything else.

**Described:** the curve of the error over training; attempt 24 at step 2,500 (would stopping early have done the same?); how well a change of brightness and a move are read from the codes (stage 420's check; the draft's Table 1); own parts and the faintest third; T1 alone, FLAIR alone; the count of what is shared; every point of the step.

## Gates (if one fails, nothing is read until it is explained)

1. The run differs from the usual network's run only in its second question (the job's own check).
2. The error printed by the training at the last step comes out again from the saved codes, the saved layers and the detail worked out in stage 418, within .01.
3. What was scored before comes back: usual, LD and attempt 25 within .002 of the table, attempt 24's reading within .002; brightness and position of the usual network and the autoencoder within .001.
4. A second program agrees within .002 and in every word.
5. No subject ID leaves the cluster; files with one row a person stay there.

## Plain explanations, named before the results

1. Blends are odd scans with double edges. If the code reads less, it may have learned things about blends, not lost recall.
2. The blended pass also doubles the scans that the networks see in a step. This test cannot tell more training from blending. Without a second question, longer training changed the readings by at most .03 (draft, Section 5.1); with one, it is not known.
3. Even with nothing learned by heart, faint things that the two scans show only vaguely lower the agreement. So 3 may well say LOWER; 4 is the fair comparison.
4. The detail is hand-picked (edges and blobs). Random filters did as well for the own-scan question; not tested for this one.
5. One copy, and people who have judged many stages. Straight lines only.

**Expected (mine):** 1 LESS 55%, NO LONGER 25%, STILL 20%. 2a BETTER 45%, NO WORSE 25%. 2b READS MORE 75%. 3 LOWER 85%. 4 NO WORSE 35%, WORSE 35%, CAN'T TELL 25%. IT WORKS 35%.

**Not tested here:** more copies, graphs, rescans, other studies, 1 mm, blending in the match, a second pass without blending.

## Amendment 1, 31 Dec 2026, 21:29 GMT: how question 1 is measured

Written while the network trained (about step 1,000 of 20,000), before it had printed any error on unmoved scans (the first comes at step 2,500, about 21:37). Seen by then: only the losses of the first 650 steps.

**What was wrong.** The detail of blends has a shift that all people share (design check: .54 and .65 of the answers' spread at an even blend, 0 without blending). The answer layer learns the average shift of the blends, about .34 and .41 by the design check, and carries it to normal scans. In the error that the trainer prints this counts as about .12 and .17 of error, though it says nothing about any person. That is as much as the .10 of question 1. The training itself is not touched by it: a shift that all people share gives the codes no gradient.

**Now.** Question 1 uses the error **with each number's average taken out**, of what is said and of what was wanted, over the people scored (the same 128 other people, unmoved scans, last step, over the same spread). Attempt 24 is measured in the same way, from its saved codes and layers:
- **NO LONGER BY HEART:** both codes at most the larger of attempt 24's two errors at step 2,500. **LESS BY HEART:** both at least .10 below attempt 24's at step 20,000. Else **STILL BY HEART**.
- The printed errors are still reported, and gate 2 (the printed error comes out again) stays and now also holds for attempt 24 at both steps.

Everything else is unchanged.
