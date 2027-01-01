# Stage 459: match different parts of the brain, straight-line version, no training

Written 29 Dec 2026, 22:42:23 GMT, before the pack existed and before any ADNI number from these programs. Rules, programs and guess: the project's assistant, word for word. Natalia, 29 Dec 2026, 22:11 GMT: "If it passes don't ask me run it". Processor only.

md5: `wbpairs.py` a1e16153807af40c7bb9eeb89eff0d2e, `run_adni.py` de5d4a3151b78525a490a522a6090d88.

## Rules

Question: straight-line versions, no networks trained. Does a code of 8 numbers, learned by matching the T1 of one part of the brain with the FLAIR of a different part of the same person, hold more of four real things than its rivals?
Judged number: R2 in new people, averaged over NfL, p-tau217, Abeta42/40 and cognition, after age, sex and head size; scanner means taken out of the scans inside every fold; 5 folds, 3 seeds; range = people drawn again 2,000 times (part "real", 8 numbers).
AN EDGE ON ADNI: different parts leads every rival (both autoencoders, the two-step autoencoder with 8, 16, 32 and 64 patterns per part, both factor analyses, draw the other part, today's match) by at least .010, every range above 0. "same part" is described only.
BETTER THAN TODAY'S MATCH: leads today's match by at least .010, range above 0 (said separately).
NO EDGE: anything else.
Gates: shuffled markers, mean of the four at 8 numbers, between -.02 and .01 for every method; age read at least .30 from 8 numbers by the best method; made-up even effect of 1%: different parts at least .50 with 8 numbers and shuffled below .01; links without a cause between 2 and 4% for every method at 8 numbers.
Described only: other sizes, single markers, links with 177 people, the saved networks.
Guess beforehand (29 Dec, 22:31 GMT): level with the two-step autoencoder, within .005 (75%); better than today's match (35%); an edge (10%).

## Addition, 29 Dec 2026, 22:46:26 GMT, before any result (the project's assistant, 22:45 GMT)

1. **Links:** the 177 people, for made-up and for real links, are drawn from the people who have all four judged markers and FreeSurfer's measures. Reason: the measures cover only 432 of the 613 (132 of the 177 no network saw), and the program keeps a measure only if every tested person has it. Two lines of `run_adni.py` changed; its md5 is now 2f5ef1d45ab412f06cc6e28f93c11e7c.
2. **The saved networks (part "nets") are left out.** Their codes are only on the cluster, one row a person, and aren't copied here. They were described only.
