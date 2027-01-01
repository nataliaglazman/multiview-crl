# Attempt 34, rule 17 (the coordinator's words, relay of 13:46:32 GMT, 29 Dec 2026, copied word for word; rules 1 to 16 stay as frozen)
17. A STRAIGHT-LINE MATCH AS A THIRD OPPONENT, 128 numbers. A reader may ask: is it the network, or would any match do? So: regularised CCA between T1's and FLAIR's patterns of the turned-up scans, fitted on the same 2,000 training people, 128 numbers a scan. Two things are tuned, the number of patterns a side (256, 512, 1,024, all) and the ridge (five values that span "none" to "strong"), and only by how well the pairs agree in held-out TRAINING people (fit on 1,600, choose on 400, fit again on all 2,000), never by the spot. Say which single number you chose by (for example the mean agreement of the 128 pairs in the 400) before you look at any reading. Read like every other code, in the same 1,000 new people.
- It reads .40 or more from both scans: then nothing may be credited to the network; the sentence is "matching, with or without a network, keeps what compression loses".
- Contrastive (128) at least .15 above it from BOTH scans in 3 of 3: "a straight-line match with as many numbers loses it too".
- Otherwise: the numbers, no sentence.
Described beside it: the same with 512 numbers; and, if it is quick, one straight line per scan trained with the network's own loss in look-alike batches (128 numbers, scans not moved, 20,000 steps).
Known: the untuned one of 28 December read .00 / .00 with 128 numbers and .43 / .72 with 512. My prediction: tuned .05 / .15. Please also print the agreement of the spot itself between T1's and FLAIR's best straight-line readings in the training people, so that I can compare it with what 2,000 people can find at all.
Group results only. Nothing else changes.
---
Settled before anything was run (cca34.py):
- The single number: the mean, over the 128 pairs, of the correlation between T1's and FLAIR's numbers in the 400 held-out training people (512 pairs for the row with 512 numbers, tuned by itself). The highest wins.
- The patterns are found again in the 1,600, so the 400 have no part in them. The 400: a fixed draw.
- Ridge: added to each pattern's variance, .001, .03, .3, 3 or 30 times the mean variance of all patterns of that scan. A winner at an end of the range is told as such.
- The trained line: numbers = one matrix a scan times all pattern sizes (each scan's sizes divided by one number, mean variance 1); the trainer's loss, written again (each number standardised in the batch, cosine, temperature .1, both ways), batches of 32 look-alikes found anew every 500 steps in its own code, AdamW, gradient cut at 2; learning rate .001 (not tuned), seed 6. It learns on patterns, not on voxels, so its steps aren't the network's.
- The spot's agreement: ridge readings of the spot in the 2,000 training people, five folds, penalty chosen inside each fold; correlation of the two readings, each one's R2, and the correlation left when the true spot is taken out. Fitted on all 2,000: the same in the 1,000 new people.
- Contrastive counts at step 20,000, seeds 6 to 8 (cache34.npz); intervals from the same 2,000 draws of people as in score34.py.
