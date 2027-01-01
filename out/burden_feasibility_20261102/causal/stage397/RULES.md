# Stage 397: score the pairings (rules fixed 28 Dec 2026, before any score was seen)

## Question
With the scans, people, width and reader held fixed, does learning a code by matching LEFT with RIGHT hold faint sizes better than learning it by matching T1 with FLAIR of the same side? And better than compression?

## Data
- Saved 2 mm scans (bank_n4_96), T1 and FLAIR, raw brightness as saved. No public network and no network of ours.
- Regions: the left region of each of the six left/right pairs among the 16 regions. The right side is the FLIPPED scan cut with the same mask, so both sides have the same shape. Midline regions are left out.
- Four views per person and region: T1 and FLAIR, each side.
- Base: 256 principal components per region and scan type, fitted on training people, both sides together. Every method starts from this base.
- Maps are learned on the 1,121 training people without labels; the reader on the 710 with all measures; scores on the 272 new people.

## Methods (each gives one map for T1 and one for FLAIR, 32 numbers each)
1. Compression: first 32 components.
2. Matching T1 with FLAIR, same side: CCA.
3. Matching T1 of one side with FLAIR of the other side (both directions pooled): CCA.
4. Reported only: rebuilding FLAIR from T1 and T1 from FLAIR through 32 numbers (reduced-rank regression), same side and other side.
5. Reported only: the whole base (512 numbers): what a linear reader could reach.
CCA's ridge is chosen without labels: highest mean agreement of the 32 matched directions in five folds of the training people, separately for each pairing, from five fixed values (.001, .01, .1, 1, 10 times the mean variance).
AT READING TIME ALL METHODS GET THE SAME SCANS: T1 and FLAIR of the side whose measure is read, side by side (64 numbers). Only the learned maps differ.

## What is read
Own part of each left and each right FreeSurfer measure lying mainly in the region (existing region table; list frozen in a file before the job). Own part: hippo383.own_parts, removing age, sex, head size and all measures outside the region EXCEPT the opposite side's measures of the same structures, out of sample. Ridge reader, penalty chosen by five folds inside the 710.
Score: R2 on the 272, averaged over measures within a region, then over the six regions.

## Verdict
Intervals: 95%, 2,000 redraws of the 272 people, the same people for all methods. Line: .02.
- A. Does the pairing matter? Method 3 minus method 2.
- B. Does matching beat compression? Method 3 minus method 1.
For each: "yes" if the gap is at least .02 and the interval is above 0; "no" if the interval's upper end is below .02; otherwise "cannot tell".
Shared patterns as a reason for the tie are SUPPORTED only if A is yes. If A is no, the explanation told to Natalia is not supported by this test and I say so. If the whole base (5) scores below .05, the test can't answer and no verdict is given.

## Reported only
- Where each pairing sits: agreement in new people of the 32 matched directions; agreement between the two views of the reader's own direction for each size; share of sizes that agree more than the 32nd matched direction (the theory says these are kept).
- Widths 16 and 64; results by region; hippocampus volume.
- Two visits: training people with two usable visits only (T1 of one visit, FLAIR of the other, same side). All pairings relearned on exactly these people, base cut to 64 components, 16 numbers. No verdict: too few people.

## Checks before the job
Made-up data only, same program: (a) loud patterns shared by T1 and FLAIR but not by the two sides: A must come out "yes" in at least 9 of 10 worlds; (b) loud patterns equally shared in both pairings: "yes" in at most 1 of 10; (c) labels shuffled: every score at most .02. If one fails, nothing runs on ADNI.

## Limits, known now
Linear stand-ins, not networks. Raw brightness favours compression's strengths and sees position and outline, not learned features. The same 272 people have been used in many earlier tests. A "yes" shows that what the pair shares matters; it doesn't show that folds are the shared pattern. Sizes seen on one side only are not expected to gain.

## Limits of the job
One job, at most 32 cores and 6 hours, on the cluster. If it stops early, it is not sent again without a new yes. No per-person values printed or copied.
