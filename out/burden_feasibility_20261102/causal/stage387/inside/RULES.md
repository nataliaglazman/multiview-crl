# Drawn landscapes: is a factor that the code misses still inside?

From the project assistant's note of 29 Dec 2026, 12:24 GMT, word for word. Nothing here had been read when this was saved.

NETWORKS: the 60 contrastive networks behind Figure 2 of the paper (stage 387 and the older ones it uses: faint disc or faint stripes at 5% of their contrast, 50,000 steps; 20 that share all eight factors, codes of 11 units; 40 that share four factors, codes of 11 and of 7 units), the 20 plain autoencoders of stage 341 at 5% (11 units, 50,000 steps), and about ten untrained starts of the same encoder. If the weights of some of them were not saved, say which, and go on with the rest.
PICTURES: newly drawn scenes that no reader or network has seen, 3,000 to fit the reader and 3,000 to score it, same drawing program and strengths, new random seed.
LAYERS: (a) the code; (b) the last convolution before the code, all its numbers; (c) the convolution before that (described only).
READER: for the code the stage's own reader (the one behind "kept", R2 of at least .40 in both looks). For (b) and (c) a straight-line reader: ridge, penalty chosen inside the fitting pictures, dual form. Read the code with this straight-line reader too.
MEASURE: R2 of the faint factor, the lower of the two looks.
RULE 1 "STILL INSIDE": among the contrastive networks that share eight factors and whose code misses the factor (R2 below .40 with the stage's reader), at least 80% hold it in layer (b) with an R2 of at least .40.
RULE 2 "TRAINING DOESN'T REMOVE IT": in at least 80% of the same networks, layer (b) reads it no more than .10 worse than the untrained start does.
Beside it, without a rule: the networks that keep it, the 40 that share four factors, the autoencoders, the untrained starts.

## Chosen here, before any reading

- All weights are saved (state.pt of stage 387's six settings and of stage 341's rebuild_disc05 and rebuild_stripes05, step 50,000). Untrained: seeds 1 to 10, the very starts of the trained runs; checked against the saved codes at step 0. Rule 2 compares a network with its own start.
- Pictures: scenes332.parts("held-out", seed 1229, pools 0 to 5, 1,000 each), rounded as held_out does; pools 0-2 fit, 3-5 score. All eight factors shared for every network: each encoder sees one look only, and one look alone has the same distribution in every setting.
- The factor is its own part, as in stages 341 and 387. Layers after their activation (GELU): (b) 64 x 4 x 4 = 1,024 numbers, (c) 64 x 8 x 8 = 4,096.
- Stage's reader: read332.read, five folds within the first 1,000 scoring pictures (the stage's own number of scenes). Which networks "miss" is decided by this; the stage's saved reading of its old scenes is kept beside it.
- Straight-line reader: every number standardised on the fitting pictures; penalty from 1e-8 to 1e3 times the mean eigenvalue, picked by leave-one-out in the fitting pictures. For fewer numbers than pictures the same answer is computed from the numbers' side.
- As a reference, the same reader on the pictures' own pixels.
- Gate: codes computed here from the weights must equal the saved codes of the old held-out scenes within .01 of a unit's spread.

## Change while running, 29 Dec about 13:05 GMT

The rows read by then (ALL-11 disc, untrained disc, untrained stripes 1 and the pixels) I had seen. The PC got busier, so the rest is read by four workers of one thread, one factor each (`ONLY`), to save time and memory. Reader, pictures and rules are the same; the rows read so far are kept.

## Repair of the straight-line reader, 29 Dec 13:20 GMT, after four autoencoder rows

One autoencoder row read -254 (disc, seed 1, ink look). Cause: nearly dead numbers in its last convolution, with a tiny spread in the fitting pictures and values up to 1e23 spreads away in others. Repair: the brain studies' own cuts (numbers with a spread under 1e-6 left out, the rest cut at +-20 spreads and standardised again). All autoencoder rows are read again with it (old ones in `before_repair/`). For contrastive and untrained networks nothing reaches these cuts, so their rows do not change: `cuts.txt` checks this for every one of them. A penalty at the upper edge of the grid means that nothing was found (R2 about 0).

## Results, 29 Dec 13:45 GMT (`out/result.txt`, one row a network in `out/networks.csv`)

**Rule 1 STILL INSIDE: YES, 10 of 10. Rule 2 TRAINING DOESN'T REMOVE IT: YES, 10 of 10.** Last convolution of the networks whose code misses the factor: disc .71, stripes .78 (untrained .61, .70; straight line on the pixels .73, .79). Autoencoders: 6 of 10 disc and 0 of 10 stripes at .40 or more (means .31, .05).
`cuts.txt`: the repaired reader's cuts touch no last convolution or code of a contrastive or untrained network; in the convolution before (described only) single numbers reach 21 to 25 spreads, so its values could move in a late decimal.
