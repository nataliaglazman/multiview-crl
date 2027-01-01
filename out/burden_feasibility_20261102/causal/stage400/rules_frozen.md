# Stage 400, rules: our region networks read the way SimCLR is read

No training. Approved by Natalia, 28 Dec 2026 15:06:43 GMT, card "Read our 16 region networks the way we read SimCLR?", answer "Run it": one GPU job (about 10 minutes) and one CPU job (about 25 minutes), group results only. Not covered: the bias test, any training, a second try after a result. These 272 people have already judged many stages, so a gain here is not a fresh confirmation.

## Pieces and layers
- Stage 212's 256 boxes, cut at the borders of stage 330's 16 regions: 532 pieces. The 434 of 0.5 ml or more are kept; the others hold 0.76% of the voxels and are left out. "256 largest" = only the largest piece of each box (together 82.8% of the voxels; the smallest has 3.2 ml).
- The 4 mm layer (after the second convolution, 32 channels) and the 8 mm layer (after the third, 64 channels), averaged in each piece. A cell counts with the share of its cube that lies inside the piece.
- "Last layer": the 13,824 numbers a region before the code, uncut, as in stage 384.

## Arms, both scans side by side
Contrastive seeds 42, 1, 2 (stage 330); the region autoencoder seed 42 (stage 352); untrained networks of seeds 42, 1, 2; SimCLR and its random twin.
- **SimCLR and its random twin are not passed through our pieces.** In stage 384's logs five public networks took about 2,900 s, so two take about 20 minutes, over the 15 the brief allows. Their saved averages over the 256 whole boxes are used, against our "256 largest". So the two sides differ a little in question 2: their boxes are whole, ours stop at the region's border.

People, split (710 people the networks trained on and 272 new), folds, reader, penalty grid, scaling of very long sets and the 1,000 resamples of the 272: stage 384's, by its own program. Score: mean R2 over the 253 measures in the 272 people, the four families of measures counting alike (as .330 in stage 384), averaged over the copies. Interval: 95%, the people and the copies drawn again together, the same copies in every arm of three (random stream 400). SimCLR, its twin and the autoencoder have one copy: only people are drawn there.

## Question 1 (main): 4 mm averages (434 pieces) minus the last layer, contrastive
- **GAINS**: at least +.02, interval above 0, AND the trained networks' 4 mm averages read more than the untrained networks' at the same layer, interval above 0.
- **A better way of reading, not something that training added**: only the first half holds.
- **No gain worth having**: the interval's upper end is below +.02.
- **Can't tell**: anything else.

## Question 2: why SimCLR starts ahead; untrained networks only
Share = (our "256 largest" averages at 4 mm minus our last layer) / (SimCLR's random twin minus our last layer); in stage 384 the last two were .243 (seed 42) and .319.
- **Mostly the way of reading**: interval above one half. **Mostly the larger network**: interval below one half. Otherwise **can't tell**; also if the twin does not lead our last layer in every resample, because the share then has no meaning.
- The untrained last layer is now the mean of three copies, so it need not be .243.

## Described only, no word
The 8 mm layer in the same pieces; the 4 mm averages cut to 512 numbers (32 components a region and scan, fitted on the 1,121 training people), alone and beside the same copy's codes (next to .322 with a second copy and .378 with SimCLR); the autoencoder in all of these against contrastive's seed 42; trained minus untrained at each layer, next to SimCLR's .409 minus .319; the groups of measures of stage 384; the own parts of the 12 medial temporal measures (stage 187's own parts, its table minus five components, read by this stage's reader, both scans side by side: not comparable with the numbers of stages 375 and 393, which average the two scans' readings).

## Gates; any failure stops the job without a result
- E1 the averages on made-up maps (constant, ramp along each axis, one lit piece) equal the mean over the piece's 1 mm voxels within 1e-5, every region. E2 and R1 same people, same order and same measures as stage 384. E3 the same pass gives the saved codes, and for the untrained networks rebuilt from their seed the saved step-0 codes, within .001 of a unit's spread. E4 and R3 every number finite.
- R2 the reader gives stage 384's numbers again within .002, every copy: last layer .330 (contrastive) and .243 (untrained seed 42), SimCLR .409, its twin .319; for .243 and .319 also with the products between people made again.
- No ID in what comes back. How often a penalty sits at the end of its grid is reported.
- Afterwards `recount400.py`, separate code, counts both words, the gains and the intervals again from the returned group results; nothing is reported if it disagrees.

## What follows
GAINS: the bias test and more autoencoder copies may be proposed to Natalia, each needing a new yes. Otherwise nothing more is run on this line. A job that fails before any result is reported first, not sent again.
