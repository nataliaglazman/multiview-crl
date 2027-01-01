# Stage 391: do the region networks memorise their training people, and is that why contrastive doesn't read more than the autoencoder?

Written 28 Dec 2026, before this stage's code and before any score. Natalia, 28 Dec 2026 09:31 GMT, answering the offer to check the
saved codes for memorising: "sure. could this also be the reason behind the low readout quality vs the autoencoder?" Saved codes only,
one CPU job, nothing is trained.

## Known before
- Own-part drop (stage 188): whole brain 2 mm .11 to .24, 1 mm (R1) .28 to .30, 16 regions at 2 mm (ER) .108, .105, .142. The 1 mm region networks (F16) were never measured.
- The whole-brain autoencoder's own part drops by about 0 (stages 188, 313).
- Smaller moves made the 2 mm network memorise more and read more (stage 333).
- Contrastive regions already read more than autoencoder regions: one scan .301 / .270, both .315 / .299 (stage 371, families alike).
- Stage 336 fitted readers on new people only, at 192 measures, but against 710 training people, not equally many.

## Codes
F16 (regions, contrastive; seeds 42, 1, 2), Ap (regions, autoencoder; seed 42 only), U16 (regions, untrained; three), R1 and P1t (1 mm
whole brain, contrastive and autoencoder at the same step; three each). Described: F16e, F16's networks at the last step, 20,000.

## Part 1: do they memorise?
- Own-part drop as in stage 188 on the top 20 components, for F16, F16e, R1, P1t, U16. Ap has one run, so no own part.
- So also the plain drop, for every model: how well a code's T1 half predicts its FLAIR half (and back) in 431 people the network trained
  on, minus the same in the 431 new people. For regions: per region, on its 32 numbers, averaged over the 16. Whole brain: top 20 components.
- Words, on the median own-part drop: MEMORISES if at least .08 (stage 188's margin); LITTLE if below .08 and at least .027; NO if below .027.

## Part 2: does it lower the readings?
A reader is taught on trained-on people and used on new ones. If memorising spoils that, teaching it on new people should help
contrastive, and more than the autoencoder.
- People scored: the 272 new people with measures, in five folds. For each fold the reader (one ridge penalty per measure, leave-one-out,
  stage 386's one_ridge) is taught on (N) the other new people, about 218; (T) as many trained-on people, ten random draws of the 710,
  R2 averaged; (all) all 710, described.
- Reading: R2 over the 253 measures, the four kinds alike. One scan = mean of the T1 and FLAIR readings; both = side by side.
- **Cost = N - T.** Extra cost = contrastive's cost minus the autoencoder's.
- 95% interval: 1,000 draws of the 272 people. Runs are averaged first.
- Words, on the extra cost, for each pair (F16 - Ap; R1 - P1t) and for one scan and both:
  IT HURTS CONTRASTIVE: at least .01 and the interval above 0. NOT THE REASON: the upper end below .01. CANNOT TELL: else.
- Control: U16's cost should be near 0 (untrained networks can't memorise). If its size is .01 or more with an interval clear of 0, the two
  groups of people differ in themselves; the costs are then read against U16's.

## Described
The gap contrastive - autoencoder under N, T and all; F16e against F16: does more training raise the drop, and does reading fall with it?

## Gates
G1 checksums of codes and code files. G2 R1's own-part drops repeat the saved ones within .002. G3 nobody is both taught and scored.
G4 a second program repeats the readings within 1e-6. G5 shuffled people read at most .02. No subject ID in any file that leaves the cluster.

## Limits
- Part 2 tests only one way memorising could hurt: a reader taught on odd codes. It can't show whether the network, while memorising,
  learned less anatomy than it would have from more people. That needs training.
- Ap is one run. The 272 people were used by many stages. N and T use 218 people, so readings are lower than the paper's.

## Expectation
F16's drop is .10 to .25 (memorises). Extra cost: not the reason 65%, cannot tell 25%, hurts 10%.
