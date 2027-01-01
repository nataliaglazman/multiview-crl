# Two-visit check on ADNI: final rules

Final 29 Dec 2026, 14:26 GMT, before the job was sent and before any change was read with the autoencoders. Approved by Natalia at 13:24 GMT ("Run it"). Nothing here changes any more; anything extra is marked "looked up afterwards".

## Question
Do contrastive networks follow a person's real change between two visits better than autoencoders do?
Asked twice: for the code (512 numbers), and for the 8 mm inner layer, where the paper finds the contrastive lead.

## What is compared
- Main pair, 2 mm: contrastive (stage 333, step 20,000) against the tuned autoencoder (stage 353, step 40,000), seeds 42, 1 and 2, run by run. Each is read at the step the paper uses.
- Described only: the autoencoder with contrastive's settings (stage 344), untrained networks, and both kinds with small matches (stages 415 and 420).
- No training. Saved weights only.

## People
- 157 people with T1, FLAIR and FreeSurfer at two visits that line up. No network was trained on them.
- 104 of them belong to the paper's 272 test people, who guided earlier choices such as the size of the moves and the 8 mm layer. So this is not a fully fresh group. The people outside the paper's bank (31) are described separately.
- Two people look like training people under another ID (stage 262). They stay in; the result without them is described.
- The earlier visit is the earlier one by date.

## Reader
The paper's reader (a ridge line plus a Gaussian kernel), fitted once on the 710 labelled people at one visit, both scans side by side. Same people and steps for both kinds of network. Ridge alone is described.

## Score
- Read change = reading at the later visit minus reading at the earlier visit, with the same reader.
- True change = FreeSurfer's change over the same two visits.
- Four measures as stage 327 defines them: whole brain, ventricles (log), hippocampus, lesion load (log; FreeSurfer's, from T1). Head size is not taken out.
- Score = correlation between read and true change across people, averaged over the four measures and the three runs.

## Decision, for the code and for the inner layer separately
- Contrastive follows change better: lead of at least .05, its 97.5% interval (10,000 resamplings of people) above 0, and all three pairs of runs positive.
- No lead worth having: the upper end of the interval below .05.
- Can't tell: anything else.

## Checks before the score is opened
1. Codes made again for the 982 people of the paper equal the saved ones to within .01 of each number's spread.
2. At the first visit, the average R2 in these people is within .10 of the paper's 272 people, for both kinds.
3. A second program, written separately, gives the same score to six decimals.
If a check fails, stop and report. No repair after a score was seen.

## Described only
Each measure alone; slope and R2 as in stage 327; people whose scanner stayed the same; visits at least two years apart; all other FreeSurfer measures; the four measures with head size taken out; how much a change of scanner shows in the read change; how many people per arm a trial would need (25% slowing, 80% power) from each reading and from FreeSurfer itself.

## Limits, known now
- The interval will be about .05 to .07 wide on each side, so only a clear lead can pass. It covers the choice of people, not luck between training runs.
- FreeSurfer's change is a noisy yardstick, and it reads the same T1 scans as the networks.
- 2 mm only. One data set, three runs of each kind.

## Changed from the first draft, before anything was run
The reader is the paper's own. Steps and seeds are named. "Not tuned on them" was wrong and is gone. Checks 1 and 2 have tolerances that chance alone won't break. The measures are named as they are. Visits are ordered by date. The two look-alikes are named.
