=== JOB 2: RULES (what do both scans show that a whole-brain code lacks? ADNI, without FreeSurfer) ===
Reason: FreeSurfer's measures are not ADNI's true factors, so a badly read measure does not prove that a network missed a shared factor. This check needs no measure and no label. Saved codes only, no training.
Idea: T1 and FLAIR are two separate scans. If a number worked out from T1 alone agrees in new people with the same number worked out from FLAIR alone, it must come from something that both scans show, whatever ADNI's true factors are. The sixteen region networks give many such numbers. A whole-brain code that held everything the scans share would hold them too.
Codes (all saved, contrastive, 1 mm): Regions = the sixteen region networks, 32 units each, three runs. Whole brain = the network with 512 units at step 20,000, three runs, the code that halves the bias for 21 of 245 measures. People: the 1,121 training people and the 431 that no network was trained on ("new people"). All scores are for new people only.
Things that both scans show:
1. For one code, find the directions in which its T1 numbers and its FLAIR numbers agree best (canonical correlation with a small ridge, 1% of the mean variance), fitted on the training people. For the regions this is done for each region by itself, for the whole-brain code at once.
2. Keep a direction if its T1 value and its FLAIR value correlate at .90 or more in the new people. The "thing" is the average of the two standardised values.
3. A code that held everything both scans show could then reach an R2 of about .95 for each thing, or more.
Measured, with the reader of Appendix A.3 (ridge, then a Gaussian-kernel ridge on what is left, settings by leave-one-out for each thing), five folds over everyone, scored on the new people, a code always read from both scans side by side:
- A: how well the whole-brain code reads the regions' things (mean R2 over the things). B: how well the region codes read the whole-brain code's things. C: how well a second run of the region networks reads the first run's things. D: the same for the whole-brain network.
- Gap = B minus A. Runs are paired 1-1, 2-2, 3-3; for C and D run 2 reads 1, 3 reads 2 and 1 reads 3. Intervals: 1,000 resamples of the new people, readers not refitted.
Why the gap, and which size counts: on made-up numbers (15 worlds) the gap is between -.03 and +.03 when both codes hold all factors, also when one code bends them far more than the other. It is +.07 to +.14 when the whole-brain code lost a fifth of the local factors, and +.19 to +.29 when it lost half. A alone would not do, because the reader has too few people to reach 1 even from a complete code.
Checks that must pass first: (1) at least 30 things in each direction and run; (2) C and D are at least .50; (3) with people shuffled, A and B are below .02; (4) the script gives the made-up results above before it sees a real code. If one fails, the answer is "cannot tell", and the paper uses only the drawn spots.
Rule:
- "The whole-brain code lacks things that both scans show" if the gap is at least .07 in the middle one of the three runs, and its 95% interval lies above .03 in at least two runs. The paper then gives A, B and C, and says that this needs no measure and no label.
- "No sign of it" if the gap is below .03 in the middle run. The paper then says so in one sentence, and the drawn spots carry the ADNI part alone.
- Anything between: "small or unclear", said in one sentence.
Described only, no rule: how many of the regions' things the whole-brain code reads with an R2 of at least .5 (at least half of the bias would go if the thing were the confounder); A for each region; the same numbers for the tuned autoencoder and the autoencoder on regions, if their codes are saved for these people.
A thing is not a true factor, and the number of things is not a number of factors. Things can also come from the scanner, because both scans of a person come from the same machine.
Cost: about half a CPU hour. Only averages, counts and intervals leave the machine.
=== END OF RULES FOR JOB 2 ===
