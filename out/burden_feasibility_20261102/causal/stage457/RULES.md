# Stage 457: parcels and small matches together, contrastive against autoencoder, at 1 mm

Claimed 29 Dec 2026, 21:21 GMT. Natalia, 29 Dec 2026, 21:20:28 GMT, on the card "Compare this code with the autoencoder's version once that one is trained?": "Yes, compare them". Beside it: "One short job, no training, no GPU: 16 parcels plus whole-brain code with small matches, ours against the autoencoder's. It runs when that training ends, probably on 30 Dec." One job, once; a failed job is not sent again without a new yes. Written before any reading of the autoencoder's small-matches networks (stage 427), which were still training.

## Known before
OURS, stage 454: reading .352, .345, .345; bias left .358 (gentler), .443 (usual). Region autoencoder at its contrastive partner's step: stage 384's saved reading; stage 352: contrastive parcels lead it. Stage 421: whole-brain contrastive with small matches .330, plain autoencoder .251.

## Codes (1 mm, step 20,000)
- OURS(s): 16 contrastive parcels (stage 330's F16, seed s, 16 x 32 numbers) + whole-brain contrastive code with 256 small matches (stage 421, seed s, 512).
- AE(s): 16 autoencoder parcels (stage 352, seed 42, the same copy in all three pairs, 16 x 32) + whole-brain autoencoder with 256 small matches (stage 427, seed s, 512).
- Pairs s = 42, 1, 2. Main numbers: mean of the three pairs. Both sides hold 1,024 numbers a scan.

## Reader and bias
Stage 384's, unchanged, as in stage 454: 253 measures, kinds counted alike, 272 people no network trained on, 1,000 resamples of these people, 95% intervals.

## 1. Reading, both scans: OURS less AE
- **OURS LEADS**: at least +.015, interval above 0, all three pairs above 0. **AUTOENCODER LEADS**: the reverse.
- **ABOUT THE SAME**: the whole interval inside -.015 to +.015, and neither of the above. **CAN'T TELL**: otherwise.

## 2. Bias left, both scans: AE less OURS, gentler and usual adjustment
An adjustment counts for one side if the mean is at least .010 in its favour, the interval is on its side of 0, and so are all three pairs.
- **OURS LEAVES LESS**: both adjustments count for ours. **IN PART, OURS**: one does, and none for the autoencoder. **AUTOENCODER LEAVES LESS** and **IN PART, AUTOENCODER**: the reverse. **NO CLEAR DIFFERENCE**: otherwise.
Also: measures with bias at least halved, of 245 (gentler, middle of the three copies, stage 395's count).

## 3. Described only
T1 alone and FLAIR alone (reading and bias); kinds of measures; what joining adds to each side (joined less its whole-brain part alone, and less its parcels alone); whole-brain parts against each other, parcels against each other; the autoencoder's parcels at their contrastive partner's step in place of step 20,000 (reading).

## Gates; if one fails no result is written
1. Every code holds the same 1,552 people in the same order, at the size named, all numbers finite; stage 427's codes and the autoencoder parcels are from step 20,000; the 272 are outside the training people.
2. Stage 454's readings of OURS, its parcels and its whole-brain part come out again, all seeds (1e-4 or less in any measure and resample), and OURS's bias with both scans, both adjustments (5e-4), with the same made-up studies (1e-9).
3. Stage 384's saved reading of the region autoencoder (at its partner's step) comes out again (1e-4).
4. If stage 427's own readings of its codes are there, they come out again (1e-4); so does its bias if there (5e-4). If not there yet, the result says "not there yet".
5. The readings saved beside each bias are the reader's own for the same code (1e-6).

## Limits, to be said with the result
- The autoencoder parcels were trained once. The luck of training them is not measured, and the three pairs share them.
- Contrastive's small matches go between T1 and FLAIR; the autoencoder's stay within its own scan. So this compares two whole recipes, not only the two losses.
- The same 272 people have judged many tests in this study.
- Intervals hold people, not the luck of training another copy.

## Sending
The job goes only after stage 427's three networks are exported and its own scoring job has been sent. Stage 427's files are read, never changed.

## Privacy
Files with one row a person stay in `adni/stage457/` on the cluster. Only group results come back; the job refuses an output that holds a participant's ID.
