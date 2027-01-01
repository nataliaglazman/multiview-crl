# Stage 427: does the contrastive network keep an edge when the 1 mm autoencoder gets small matches too?

Claimed 29 Dec 2026 08:07 GMT. Rules written before any training or reading of this stage; the time of freezing is in `frozen_at.txt`.
**Approved:** Natalia, 29 Dec 2026 07:57 GMT: "Also for the small matches can we compare 1mm contrastive and autoencoder?" Set-up, limits and go by the project's assistant (08:06 GMT): three 1 mm autoencoders with own-scan small matches, at most 17 GPU hours each, then one scoring job without a GPU. Not covered: a contrastive network with own-scan answers at 1 mm (the like-for-like twin), more seeds, other weights, a second try after a result.

## Question

At 1 mm the contrastive codes with 256 small T1-FLAIR matches read .330, the plain autoencoder .251 (stage 421). At 2 mm the autoencoder came close once it had small matches of its own (.301 against .311, stage 420). Does the contrastive network keep an edge at 1 mm when both have small matches?

## The one change to the autoencoder

Stage 313's 1 mm autoencoder exactly (whole scans of 192 voxels, five convolutions, 512 numbers a scan, seeds 42, 1, 2, look-alike batches of 32, 20,000 steps, T1's network and decoder forward and backward first, then FLAIR's), plus stage 421's small matches (256 boxes, 8 numbers a box, temperature .1), with two differences that an autoencoder needs:

- **The same scan answers.** An autoencoder sees one scan type. The code of the moved scan asks; the answers are the 8 mm layer of the same scan UNMOVED: the picture that the autoencoder must rebuild anyway goes once more through the first three convolutions, with the gradient on. (Answers from the very same moved picture would be easier than the contrastive network's task, whose two scans are moved apart.)
- **The weight is steered.** Rebuilding and matching losses have different sizes, so an equal weight would mean nothing. The small matches' gradient at the code is held at the share of the main loss's gradient that it had in stage 421's network of the same seed (weight 4 there; measured at the start of each job over that network's ten saved steps, as in stage 420). It is measured at step 1 and every 50 steps and counts from the next step on, because the two scan types run one after the other; so step 1 trains without small matches.

Heads' gradient limited by itself; heads used in training only. Saved every 1,000 steps.

## The reading

As in stage 421: reading R2 of 253 FreeSurfer measures, four kinds counting alike, codes of both scans, the paper's reader, 982 people in five folds, scored on the 272 people that no network trained on; 95% interval over people and seeds, 1,000 draws. All codes at step 20,000.

**Rule.** Main number: contrastive with small T1-FLAIR matches (stage 421) minus autoencoder with own-scan small matches; three pairs of the same seed.
- **CONTRASTIVE KEEPS AN EDGE:** at least .015, interval above 0, all three pairs ahead.
- **THE AUTOENCODER IS AHEAD:** -.015 or lower, interval below 0, all three pairs behind.
- **LEVEL:** the whole interval lies within .015 of zero.
- **NO EDGE SHOWN:** the difference is between -.015 and .015 and the interval reaches further.
- **CAN'T TELL:** .015 or more either way, but the interval or a pair disagrees.

.015 is lower than stage 420's .03 for an edge. There the question was whether a large lead stood; here both networks have small matches, and .015 is the "worth having" line used everywhere else.

One try: no other weight, share or step after seeing this.

## Gates (if one fails, nothing is read)

- **S, in each job:** the share is measured on stage 421's network of the seed; the losses on these batches are within 30% of those logged in training; ten saved networks.
- **P:** weight 0 for 500 steps, the small matches computed all the same, gives the plain autoencoder's own rebuilding loss within .005 or 2% at every 50 steps, and both held-out losses before training within .002. The matching loss, which an autoencoder does not train, is written down only.
- **M:** those 500 steps show memory and seconds a step. More than 3.0 s, or no room in the time left: nothing is trained.
- **T:** settings equal the partner's but for the small matches; 11 evaluations; finite; same start; the small matches were on.
- **R1** people and codes as named; **R2** stage 421's readings of its nine whole-brain codes come out again within .0001; **R3** finite; **B1** stage 421's bias of one code within .0005; both scans adjusted for.
- `recount427.py` counts the answer again without sharing code.

## Described only, no word depends on it

Bias left, gentler and usual adjustment, with intervals; how many of 245 measures have their bias at least halved; each scan alone; lesion load; the four kinds; the 12 memory measures' own parts; what small matches add in each kind of network over its own version without them; how often a small match is right for training and validation people.

## What this cannot show, named before the results

1. **Two things differ, not one:** the main loss (match T1 with FLAIR, or rebuild the scan), and whose boxes answer (the other scan's or the own). At 2 mm own-scan answers were no handicap: the contrastive network read .010 better with them (stage 420). At 1 mm this is not known; the twin that would tell (contrastive with own-scan answers) is not approved.
2. The unmoved answers are new here; stage 420's autoencoder at 2 mm answered from the same moved picture. So the 2 mm and 1 mm autoencoders with small matches are not the same set-up.
3. The share is measured in the contrastive network and carried over to the autoencoder. Another share might suit it better; none is tried.
4. All networks learn by heart: the plain autoencoder rebuilds training people far better (.14) than validation people (.43) at step 20,000.
5. The same 272 people have judged many stages.

## Cost

Estimate 2.4 to 2.7 s a step, 13 to 15 hours a copy; each job stops for good at 61,200 s (17 hours) over all its starts.

## Correction after a crash, before any training (29 Dec, 09:23)

The first three jobs (09:18) stopped after 20 seconds in gate S, out of memory: at 1 mm the first batch's graph through both networks was still held while the second batch was loaded. Gate S asks only for the gradients at the code, so the networks now run without a graph there. `test_share427.py`: losses and both gradients are the same to the last digit. Nothing had been trained or measured. Rules, gates and lines are unchanged. Sent again as burden-s427b-*, logs stage427b_*.
