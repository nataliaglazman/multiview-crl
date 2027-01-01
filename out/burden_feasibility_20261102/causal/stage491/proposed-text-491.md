# Stage 491: proposed text for the draft (Natalia decides; the draft is not changed)

For Section 7, "Why omissions matter", **if the new network replaces LD** (stage 487 allows it). RECIPE stands for the name that the paper gives to the new training.

Now:
> With InfoNCE, the true edges are recovered with an F1 of 0.58, and with LD of 0.68 (difference 0.098 [0.042, 0.154]). The measured values reach 0.93.

Proposed:
> With InfoNCE, the true edges are recovered with an F1 of 0.58, and with the code of RECIPE of 0.66 (difference 0.073 [0.013, 0.134]). From its aligned output, on which T1 and FLAIR agree best, the F1 is 0.64, and the difference is no longer established (0.055 [−0.010, 0.120]). The measured values reach 0.93.

Optional, one sentence on the reason:
> A graph finds the links of a region only as far as its prediction carries something of its own: in the aligned output, the predicted hippocampus is about as accurate as with InfoNCE + LD, but so mixed with its neighbour, the entorhinal cortex, that fewer of its links are found (0.23 instead of 0.39).

**If LD stays**, the wording of `stage489/proposed-text-489.md` holds.

## Do not write

- that it takes the network to bring this back: a formula without a network does as well as its aligned output in agreement and reading (stage 493), and in graphs too (stage 496, same agreement: differences -.006 [-.035, .023] and +.008 [-.019, .036]);
- that the aligned output gives better graphs than InfoNCE (0.055 [−0.010, 0.120]);
- that the new network gives better graphs than LD (code −0.025 [−0.060, 0.010]);
- that it brings back the links of the hippocampus (0.29 and 0.23 against 0.26 with InfoNCE);
- the hippocampus result as a planned test: it was looked at after the answer, among 56 comparisons.
