# Stage 394: peel and repeat on simulated brains. Does the second network find the factor the first one misses?

Rules, 28 Dec 2026, written before any training. The project's assistant asked for the test (10:48 GMT) and said "go ahead with your plan as written", with three points that are worked in (10:56 GMT): the lab PC's card only, nothing on the cluster. Another session of Natalia's goes first on the card.

**Question.** Stage 302 put a faint spot into its simulated brains, linked to brain size. No whole-brain contrastive code of 11 numbers held it: 0 of 10 with look-alike batches (W), 0 of 10 with random ones (Wr). If what a Wr code explains is taken out of both scans and the same network is trained on the rest, does the new code hold the spot?

**First codes A:** Wr's saved networks, seeds 6 to 10, at step 20,000. **Second networks P:** Wr's command word for word on the leftovers of A, seeds 11 to 15 (A6 with P11, ... A10 with P15). **Plain copies C:** Wr's own runs of seeds 11 to 15, which exist: each starts from the same untrained network as its P, so P and C differ in the scans they saw and nothing else.

**Leftovers** (as stage 392): T1 and FLAIR apart, learned on the 2,000 training subjects: the mean scan and the images of A's 11 numbers by a straight-line fit (unmoved scans, ridge .001 times the mean variance); the projection on the span of the 11 images is taken out of everyone's scans (training, validation, test), the same fixed step for all; one size factor a scan type. Voxels that are zero in all training subjects stay zero. Five banks of 3.4 GB.

**No i-Mix.** First the check asked for: how much more the two views' codes agree in Wr's training people than in new people (stage 188's drop, the whole code) at step 20,000, for each of the five. If the drop is .10 or more, I say so before training and we decide again.

**Reading.** Stage 302's own reader and bar: "held" = the spot's own part at .40 or more in both views, 1,000 test subjects. A P code is read from the leftovers it was trained on.
- **The answer, from the number of the five P codes that hold the spot:** 4 or 5 "finds the missed factor"; 2 or 3 "sometimes"; 0 or 1 "does not". Beside it Fisher's test, one side, against Wr's 0 of 10: 5 gives p = .0003, 4 .004, 3 .022, 2 .095, so 2 alone would not tell P from copies.
- **With 2 or 3 of five, five more runs follow the same way** (A = Wr seeds 11 to 15, P = seeds 6 to 10, copies = Wr's runs 6 to 10), and the answer is then given for all ten in stage 302's words: 8 to 10 "finds the missed factor", 3 to 7 "sometimes", 0 to 2 "does not". With 0, 1, 4 or 5 of five it ends there.
- **From A + P** (22 numbers, each code divided by its size): how many of five hold the spot, against A + C (stage 302 joined W with Wr and found 0 of 10).
- **Stage 302's treatment task, the spot a confounder:** bias with A + P against A + C, paired by seed and task, 95% interval. "Repairs the estimate" if A + P's bias is lower by .02 or more and the interval is above 0 in both views. For scale: W alone .093, W + the region's code .049, W + the true spot .026.
- **Is a network needed at all? Described, no rule:** the 11 pairs of patterns that agree most between the two scans' leftovers (straight lines, 100 components a scan, learned on the training people): do they hold the spot?
- **Described:** the other seven factors from P and A + P; the training curve of the spot at the ten kept checkpoints; how much of P's numbers A predicts, beside C's; the estimated graph.

**Controls and checks; if one fails, nothing is read.**
- The untrained P networks on the leftovers must not hold the spot (0 of 5).
- The loss at step 20,000 is at most half its step-50 value in every P run. (Stage 302 also asked that brain is held. That cannot be asked of P: brain is taken out.)
- A's numbers predict no voxel of the training subjects' leftovers (slope under .001 of their spread); 16 subjects' leftovers worked out a second way; windows seen by the trainer equal the leftovers.
- Stage 302's readings of the ten Wr codes used here come out again.
- The trainer uses no "voxel is not zero" mask in Wr's command (read in the code: only the tail pool, the half views and the rebuilding loss do, and Wr's network has none of them). This matters because leftovers are not zero where one person's brain ends inside the others'.

**A look before training (processor, minutes):** is the spot still in the leftovers? The strength of its image in the test subjects' leftovers beside the scans, with the true value known. The strength is the size of the slope image on the spot's own part inside stage 302's cube, its chance level from shuffled people taken off. If less than half is left in either scan type (median of the five), I stop and say so.

**Known before, from drawn pictures** (the project's assistant): the autoencoder treated the same way also found the missed lesions when 128 patterns were taken out (.29 to .41), but with 32 patterns only in two of four worlds (.29, .23 against .05, .05); contrastive found them in all four with 32 (.19 to .45). So a pass here says that peeling works, not that it is special to contrastive.

**Limits known beforehand.** One spot, one strength, one bank, five runs: with a true rate of 7 in 10, "4 or 5" comes out only 53 times in 100. The simulated brains also carry noise shared by both scans; P may match people on that and learn neither the spot nor anything else. A and P together have 22 numbers, as A and C have.

**Expected (low confidence):** finds it 35%, sometimes 25%, does not 40%.

**Time.** Training: Wr's five side by side took .28 to .31 s a step, so 20,000 steps are about 95 to 105 minutes with the card to itself. Before it, building, rehearsal and leftovers about 40 minutes; after it, reading about 20. About 2 h 45 min in all, of which the card about 1 h 45 min. It needs about 15 GB of the PC's memory, 17 GB on /data (341 GB free) and the card alone.

---

# Log (the rules above are frozen in `rules_frozen.md`, time in `frozen_at.txt`)

- `build394.py` (leftover banks in /data/natalia/stage394, the two looks), `run394.sh` (training), `score394.py` (reading), `env394.sh`.
- Reader tested with stage 302's region codes in P's place (`standin.log`, 10 of 100 tasks): 4 of 5 hold the spot, 5 of 5 from A + P, 0 of 5 from A + a plain copy, untrained 0; the treatment task says "repairs the estimate"; stage 302's readings of the ten Wr codes come out again exactly.
- **Before training, 28 Dec 11:14.** Stop 1 does not apply: the two views' codes agree at .93 to .95 in Wr's training people and .008 to .009 less in new ones (limit .10). Stop 2: the measure in the rules (slopes of the whole cube on the own part) is too noisy to judge by. It gave shares from .32 to 1.00, and in one bank no image even in the scans, because the spot is only 3 to 5% of what differs between people in the cube. So I measured it exactly (`spot_left394.py`): the spot is the scan minus the same person's scan in the main bank, and **99% of it is left in all five banks, both scan types**. Beside everything else in the cube it is 2 to 4 times as strong in T1 leftovers as in T1 scans, 1.6 to 2.7 times in FLAIR. Changed before any training.

## Result, 28 Dec 2026 (trained 11:14 to 13:59, read 14:10 GMT; `read.log`, `run/scores.json`)

**The second network does not find the factor the first one misses: P holds the spot in 0 of 5.** All checks pass. By the rules it ends here, no second five.

| Codes that hold the spot, of 5 | |
|---|---|
| P, the second network on leftovers | 0 (reads -.13 to -.06; at none of ten checkpoints above .00) |
| A + P | 0 |
| A + C, a plain copy | 0 |
| the straight-line list of 11 pairs of patterns | 0 |
| untrained P | 0 |

- **Treatment task: does not repair the estimate.** A + C minus A + P: T1 -.004 [-.020, +.010], FLAIR -.009 [-.028, +.009]. Bias with A alone .199 / .211, A + P .123 / .133, A + C .119 / .125: any second code helps the same.
- P trained normally (loss .22 to .26 at step 20,000, from 7 to 9 at step 50).
- **Why, a look after the reading (`curved394.py`, no rule): P learned the known factors again, in a curved form.** A straight line from A's numbers predicts 7% of P's numbers (plain copy 93%), a curve 80% (plain copy 97%), the seven known factors 76%. P by itself holds brain, temporal, lr and sulcal in 5 of 5 and thickness in 4. Taking out 11 straight-line images leaves the bends of the same factors in the scans, and they are far stronger than the spot (99% of which was still there, at 5 to 14% of what else differs in its place).
- **For stage 392:** its described row "how much of P's numbers the first code predicts" is a straight line and can look small for the same reason. It needs the curve beside it before anyone says that P is new.
- Limits: one spot, one strength, five runs, whole brain, 11 numbers, no i-Mix. Not shown: that more thorough peeling (curved, or more patterns) would find it.
- Correction, 14:25: the drawn pictures' "said by the first" (.06 to .11) already contains a curve (`pix_b.py`, `said` uses the ridge-then-kernel reader), so there the second network was mostly new; the warning about straight lines is for stage 392's `told` alone.
- **Look at better ways of taking out, 14:28 to 14:40 (`ways394.py`, `left_ways394.py`; one first code, seed 6; nothing trained; Natalia, 14:26: "Is there any way around this?").** With the images of the 66 squares and products too (77 patterns), 5% of what differs between test people is left in T1 (33% with 11), 99% of the spot, and the spot stands at .21 of the rest of its cube (.05; scans .03). Squares of other people do nearly the same (6% left, .18), so it is mostly the number of strong patterns that counts, not the bends. The list of 11 / 40 pairs still reads brain at .65 / .75 (.90 before) and lr at .54 / .75; the spot at no setting. Subtracting a curve's prediction person by person: brain .52 / .68. So cleaning does not close the way back. Suggested to Natalia: contrast only the part of the second code that a curve from the first code does not predict; waits for their yes.
