# Stage 408: do the contrastive region networks leave less bias read at the 8 mm averages than in their own codes?

Asked for by the project's assistant, 28 Dec 2026, 17:16 GMT, as preparation. Natalia said yes at 17:42:28 GMT: "Run it" on the card "Run the same bias test on our 16 region networks?" ("One CPU job of about 30 minutes, no training. Untrained networks go beside it, to show what training adds. Rules first."). No training, no graphics card.

## Rules (the coordinator's, before any number of this stage)

Bias left over the 253 measures with families alike, both scans, stage 406's program and adjustments (the gentler one decides, the usual one beside it), the 272 new people. Layers as saved by stages 400 and 406.

**Arms:** contrastive regions, seeds 42, 1, 2, at the 8 mm averages (stage 400's 434 pieces, uncut) and in their codes; the region autoencoder, seed 42, both ways; stage 400's three untrained region networks at the 8 mm averages; stage 406's six untrained whole-brain starts at the 8 mm averages; public SimCLR's 256-box averages uncut. Stage 406's six contrastive whole-brain pieces are used again.

**Question 1 (main).** Do the contrastive region networks leave less bias read at the 8 mm averages than in their own codes?
- LESS BIAS: at least .02 less with the interval above 0 (people and copies drawn again).
- NO GAIN WORTH HAVING: the interval's upper end is below .02.
- CAN'T TELL: anything else.

**Question 2.** Does training matter for this? Contrastive against untrained networks, both at the 8 mm averages, same line and words: (a) regions, three against three; (b) whole brain, six against their own six starts.

**Described only:** regions against whole brain at 8 mm; contrastive against the autoencoder on regions, seed 42; SimCLR uncut beside the regions; by group.

**Checks.** R1 the saved products are of the same people and measures in the same order. B1 the region codes give stage 384's bias again, every measure over all the new people within .0005 (the largest distance in a resample is printed for the record). B2 stage 406's contrastive 8 mm result comes back from its pieces (each of the six networks' mean over the 253 measures and all the new people, within 1e-9). Every arm used the same made-up studies. No IDs in what comes back. A second program recounts the words.

## Details

- Interval: 2.5 to 97.5 % of 1,000 draws of the people (stage 384's), in each of which the copies are drawn again. Question 1 and 2b: the same copies on both sides (same network; same start). Question 2a and regions against whole brain: drawn separately, because the copies aren't pairs. One-copy arms: people only.
- 18 sets, one job, 14 at a time. Products between people are those saved by stages 384 and 400; only the six whole-brain starts' are made here, from stage 406's saved averages with its program. If the job stops at a check it is not sent again without asking.

## To be said with the result

- The 8 mm layer was picked in stage 400 because contrastive regions READ best there on these same 272 people, so a lower bias there is likely, and this is a measurement of how much, not an independent confirmation.
- The untrained region networks are random networks of the same shape, not the exact starts of the trained runs. The six whole-brain starts are the exact ones.
- Known before: region codes .377 and SimCLR's features cut to 512 .341 (stage 384); whole-brain contrastive .430 in its codes and .373 at 8 mm (stage 406). SimCLR uncut, the untrained networks and the regions' 8 mm averages were never scored for bias.
- Three copies are few: an interval that draws three copies again understates how much copies vary.
