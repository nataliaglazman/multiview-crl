# Stage 454: the joined code once more. Less bias? Do small matches inside parcels still add? Are parcels more than a second copy?

Claimed 29 Dec 2026, 20:28 GMT. Natalia, 29 Dec 2026, 20:27:52 GMT, on the card "Run one more check on the saved ADNI codes before training anything?": "Yes, one more check". Beside it: "No training, no GPU, one short job: does the joined code also leave less bias, and do small matches inside the parcels still add anything beside it?" One job, once; a failed job is not sent again without a new yes. Written before any reading below.

## Known before
Stage 453's readings (both scans): P16 .319, .316, .312; W .332, .328, .330; P16+W .352, .345, .345; P16+U .329, .321, .323; P42+S .257; P42+P1 .240, P42+P2 .238. Stage 421's bias left, gentler / usual adjustment, mean of three: P16 at its own stopping steps .377 / .458, W .376 / .450, U .426 / .479, nothing adjusted .633; measures halved, of 245: 52, 39, 21. No bias of a joined code here, and no join of three codes, has been read.

## Codes (1 mm, step 20,000, seeds 42, 1, 2)
P16: 16 parcels x 32 numbers. W: whole brain with 256 small matches, 512. U: whole brain with one match, 512. P42, P1, P2: four parcels (g03, g05, g09, g10), plain; S: the same with small matches (stage 426, seed 42). Rs: P16 at each parcel's own stopping step (the code behind .377 and .458), only for the gate and described.

## Reader and bias
Stage 384's, unchanged: 253 measures, kinds counted alike, both scans side by side, 272 people the networks never saw, 1,000 resamples of these people, 95% intervals. Bias: stage 384's `bias_part`, as in stage 421: made-up studies with 253 measures as confounders, gentler and usual adjustment. The intervals hold people, not the luck of training another copy.

## 1. Does P16+W leave less bias than P16?
Main number: bias left by P16 less bias left by P16+W, mean of the three seeds, for each adjustment.
- **LEAVES LESS**: at least .010 and the interval above 0, by both adjustments. **IN PART**: by one of them. **NO GAIN**: otherwise.
Described: W alone, P16+U, two copies of W joined (as many numbers as P16+W), Rs; each seed; kinds of measures; measures whose bias is at least halved, of 245 (gentler, middle of three copies, stage 395's count); P16 and P16+W with T1 alone.

## 2. Do small matches inside the parcels still add beside W?
Main number: R2 of P42+S+W42 less the mean of P42+P1+W42 and P42+P2+W42.
- **STILL ADDS**: at least +.010 and the interval above 0. **NOTHING LEFT TO GAIN**: the interval's upper end is below +.010. **CAN'T TELL**: otherwise.
Described: with W1 and W2 in place of W42; kinds; one scan. One copy of S, four parcels.

## 3. Do the parcels add more than a second copy of the whole-brain network?
Main number: R2 of P16 (seed 42)+W42 less the mean of W42+W1 and W42+W2. All hold 1,024 numbers a scan.
- **PARCELS ADD**: at least +.010 and the interval above 0. **NO MORE THAN A SECOND COPY**: the interval's upper end is below +.010. **CAN'T TELL**: otherwise.
Described: the same from seeds 1 and 2; kinds of measures; one scan.

## Gates; if one fails no result is written
1. Every code holds the same 1,552 people in the same order, at the size named, all numbers finite; the 272 are outside the training people.
2. Stage 453's readings of P16, W, U, P16+W and P16+U, all seeds, come out again (largest distance in any measure and resample 1e-4 or less).
3. Stage 421's bias of Rs and W, all seeds, comes out again (5e-4 or less, any measure and resample, both adjustments), with the same made-up studies (1e-9); the count of halved measures gives 52 and 39.
4. The readings saved beside each bias are the reader's own for the same code (1e-6). First written as 1e-9; in the rehearsal on made-up people rounding alone gave 2.4e-9, while another code's readings are 1.2 apart. Changed 29 Dec 2026, 20:38 GMT, before any real reading.

## Privacy
Files with one row a person stay in `adni/stage454/` on the cluster. Only group results come back; the job refuses an output that holds a participant's ID.
