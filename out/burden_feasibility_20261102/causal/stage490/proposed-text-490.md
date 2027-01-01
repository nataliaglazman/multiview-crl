# Stage 490: proposed text for the draft (Natalia decides; the draft is not changed)

## Short version, Section 5.2 "The Price", after "... with an R² of 0.35 instead of 0.61."

> Lower agreement does not mean that the recovered anatomy belongs to one scan. We split each representation into the directions on which the two views agree (held-out correlation of at least 0.5) and the rest, and read the region-specific part of each brain measure from FLAIR alone, although the measures were made from T1. The rest holds 1% of the variance for InfoNCE and 30% for InfoNCE + LD, but only 9% of the anatomy that LD's representation of FLAIR contains. The directions that agree contain more of it than the whole representation of InfoNCE (R² of 0.108 instead of 0.098, difference 0.010 [0.003, 0.017]). The rest is not purely view-specific either: judged by encoders that saw only one type of scan, 35% to 59% of it is present in both.

"Region-specific part" = what the five main patterns of the 253 measures do not explain; define it where it is first used.

## Section 7, Limitations, first sentence

Now: "Every missing factor that we can name is one that we introduced ourselves."
This can become weaker: measured anatomy that both scans show is missing from InfoNCE too (sentence above). Only after the comparison has been repeated, because it was added after reading.

## If the network with alignment built in holds up in copies 2 and 3 (stage 487)

It is the cleaner "bring it back": 96% of its variance lies where the views agree, and there it holds 28% more of this anatomy than InfoNCE (one copy). It would replace LD + projection + alignment after training. Decide the comparison before looking at the two copies.

## Do not write

- that the part on which the views agree little is "specific to one scan" (35% to 69% is present in both);
- that the alignment after training throws away all that LD recovered (the part it turns down holds about a tenth of the anatomy in the code, about half of what LD added);
- anything about the graphs from this stage;
- the numbers of the agnostic network or of the built-in alignment as if they were means of several runs (one copy each).
