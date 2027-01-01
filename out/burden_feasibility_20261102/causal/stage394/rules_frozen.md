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
