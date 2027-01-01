# Stage 453: saved codes joined. Would parcels gain from separate numbers for small matches, and how much of a parcel's code do the others tell?

Claimed 29 Dec 2026, 20:12 GMT. Natalia, 29 Dec 2026, 19:59 GMT, on the parcel pilot (stage 426): "is there not a way around this?" Built and rehearsed on made-up numbers only. **Nothing is sent before Natalia's yes** (file APPROVED). One job without a GPU; no training. Written before any reading of this stage.

## Known before (so not a fresh look)
Stage 426, four parcels, both scans: plain .236, .231, .222 (seeds 42, 1, 2), small matches S .243, fine-detail task T .211. Stage 421, 1 mm, seeds 42, 1, 2: whole brain with small matches .332, .328, .330; one match .276, .259, .272. 16 parcels .318, .316, .311 at their own stopping steps. No joined code below has been read.

## Codes, all at step 20,000, 1 mm
- P42, P1, P2: four parcels (g03, g05, g09, g10), plain, 4 x 32 numbers a scan. S, T: the same parcels, stage 426, seed 42.
- R42, R1, R2: all 16 parcels (stage 330's F16), 16 x 32 numbers. n42, n1, n2: whole brain with 256 small matches (stage 421), 512. d42, d1, d2: whole brain with one match (stage 276), 512.

## Reader
Stage 384's, unchanged: 253 measures, kinds counted alike, both scans side by side, 272 people the networks never saw, 1,000 resamples of these people, 95% intervals. "Joined" is the reader's own way: the codes' numbers side by side, each scaled alike.

## A. Is the split code worth training?
Main number: R2 of P42+S less the mean of P42+P1 and P42+P2. Both sides hold 8 x 32 numbers a scan.
- **WORTH TRAINING**: at least +.015, and the interval above 0.
- **NOT WORTH TRAINING**: the interval's upper end is below +.015.
- **CAN'T TELL**: anything else.
Described only: the same with T; P1+S and P2+S less P1+P2 (S began from seed 42's start, so P42 and S may overlap more than P42 and P1); each code alone; one scan; kinds of measures.
One copy of S, four parcels. A joined code shows what two separately trained networks hold; one network with separate numbers may hold less, or more.

## B. Do small matches over the whole brain add to the 16 parcels?
Main number: R2 of R42+n42 less R42+d42. Same three words, "ADDS", "DOES NOT ADD", "CAN'T TELL", same line of .015.
Described only: R42 alone, n42 alone, d42 alone, R42+n42 less n42 and less R42; seeds 1 and 2 (R1+n1 less R1+d1, R2+n2 less R2+d2) and the mean of the three.

## C. How much of a parcel's code do the other 15 tell? (all 16 parcels, seeds 42, 1, 2)
- For each scan type apart, a ridge predicts a parcel's 32 numbers from the other 15 parcels' 480 numbers of the same scan type and seed. All numbers scaled on the fitting people. One penalty per predicted number, from 10^-2 to 10^6, by five-fold cross-validation inside the fitting people. Leftover = the number less its prediction.
- Fit 1 (main): on the 1,280 people outside the 272. 1,121 of them trained the networks, which know them by heart. Fit 2 (described): only on people the networks never saw (431), in five folds; nobody is predicted by a fit that held them.
- Finding the person, on the 272: for each parcel and seed, each person's 31 nearest others among the 272, by distance over the parcel's whole T1 and FLAIR code (each number scaled over the 272). The same 32 for the whole code and the leftover. Hit: among these 32, the person's own FLAIR has the highest cosine with their T1 (numbers scaled over the 272). Chance 1/32 = .031.
- Reported: hits for the leftover and for the whole code; share of the code's spread that the other parcels predict on the 272 (1 less squared error over spread about the 272's mean, mean over the 32 numbers and both scan types). Means over parcels and seeds, per parcel, per seed. Intervals: people drawn again, 1,000 times, their lists of 32 kept. FLAIR to T1 described.
- **How C is read is still open.** The project's assistant sends the rule, made on made-up people; it goes into `RULES_C.md`, frozen before the job is sent. Without that file C gives numbers and no word.

## Gates
1. Every code holds the same 1,552 people in the same order as R42, at the size named above, all numbers finite.
2. The reader gives stage 426's readings of P42, P1, P2, S and T again (largest distance in any measure and resample 1e-4 or less).
3. n and d, seeds 42, 1, 2, give stage 421's main numbers again (1e-3 or less).
4. The 272 are all outside the training people.
If one fails, nothing is read. A failed job is not sent again without a new yes.

## Privacy
Files with one row a person stay in `adni/stage453/` on the cluster. Only group results come back; the job refuses an output that holds a participant's ID.
