# Stage 494: proposed text for the draft (Natalia decides; the draft is not changed)

For the place where the cost of alignment is discussed (Section 5.3, or Section 7 after the graph sentence):

> Why does alignment cost graph accuracy? We split each predicted brain measure into a general pattern, which the other six measures predict, and its own part. Both scans show the own parts equally well (R² of 0.30 each), but their predictions match less on them than on the general pattern (r = 0.76 instead of 0.90), so the alignment weakens them more. This is what the graph misses: after two alignments the F1 falls from 0.67 to 0.58, and with only the own parts restored it returns to 0.67. With only the general pattern restored it reaches 0.62.

If the new network replaces LD, one more sentence:

> The same holds for what the new training brings back: with only its own parts exchanged for those of RECIPE, InfoNCE reaches the F1 of RECIPE (0.67 instead of 0.58).

## Do not write

- that it takes the network to bring this back: a formula without a network does as well as its aligned output in agreement and reading (stage 493), and in graphs too (stage 496, same agreement: differences -.006 [-.035, .023] and +.008 [-.019, .036]);
- that the loss is mostly or only the own parts' (the planned test of that was missed: difference of the two shares 0.043 [−0.002, 0.088]);
- that one alignment lowers the F1 as if it were established (−0.029 [−0.065, 0.007]);
- that this explains the step from the new network's code to its aligned output (0.66 to 0.64): there the own parts' share is 0.001;
- that FLAIR shows region detail less clearly than T1 (0.30 each).
