# Suggested wording from stage 495 (not put into the draft)

**For Section 7, after the graph scores (one passage):**

> The trade-off between alignment and graph recovery does not depend on training a network. We computed numbers from each scan with fixed random filters, took the mixtures on which T1 and FLAIR agree best across the training pairs, and turned down the mixtures on which they agree less, step by step. No label was used. As the agreement between the two scan types rose from 0.26 to 0.85, the graph F1 fell from 0.68 to 0.51 (difference 0.17, 95% interval 0.11 to 0.23). The links of the thalamus, hippocampus, entorhinal cortex and frontal area were lost first; those of the ventricles and lesions stayed.

**Use stage 496's version of the next passage (`../stage496/proposed-text-496.md`): the exact formula does as well as the network, so "within the margin of error" below is out of date.**

**If the new network is in the paper, next to its graph scores:**

> At equal agreement, the network's graphs scored 0.02 to 0.03 higher than those of the formula, a difference within the margin of error (0.016 [-0.016, 0.048] for its code, 0.029 [-0.008, 0.066] for its aligned output). We therefore do not claim that a trained network is needed for the better graph.

**Can be added (stage 492, main checkout, `causal/stage492/NOTES.md`; reading only, no graphs were tested there):**

> In 1,354 participants of four further studies, the numbers computed by the formula explained the brain measures as well as the network's output did (mean R² 0.380 against 0.377), at the same agreement between T1 and FLAIR (0.675 against 0.673).

**An answer to "all your labels come from T1" (Section 5 or 7, from the follow-up):**

> All of these measures are computed by FreeSurfer from the T1 scan. Whatever a code of the FLAIR scan alone tells about them is therefore information that both scans carry. Read from FLAIR alone, the network with the added objective still explains more of the 253 measures than the usual contrastive network (difference in R² 0.030, 95% interval 0.020 to 0.041) and recovers a better graph (F1 0.64 against 0.57, difference 0.07, 0.02 to 0.12). What the contrastive objective leaves out is thus not only T1's own.

**Do not write**

- that it takes the network to bring the links back, or that the formula does as well in graphs: the test can't tell;
- that appearance or style is removed;
- the first passage's numbers without "described after the planned analysis": the line of agreement against F1 was not among the planned tests;
- the formula's numbers as final: here it was fitted on 783 of the 1,121 training people. Stage 496 would give those of the exact one.
