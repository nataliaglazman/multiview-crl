# Stage 426: small matches and a fine-detail task inside four parcels (a pilot). Rules, written before any code or run.

Written 29 Dec 2026; the time of freezing is in `frozen_at.txt`. Natalia, 07:56:19 GMT: "I think we should also continue working on the parcel networks to improve them". Approved 07:57:43 GMT on the card "Train four parcels with the two additions that helped the whole-brain network?": "Try both on 4 parcels" ("Small matches in 4 networks, the fine-detail task in 4 others, one copy each. About 8 GPU hours, 11 at most, then one scoring job.").

## Known before
Small matches: whole brain +.055 with own-scan answers at 2 mm (stage 420), +.061 with the other scan's at 1 mm (421). Fine-detail task: whole brain at 2 mm +.055, three copies (418 L2). Neither was trained inside a parcel. Fine detail set beside the 16 parcel codes, without training: R2 +.010, can't tell (418 K). In these four parcels longer training and i-Mix gave no gain (416): four-parcel code .236, .231, .222 for F16's seeds 42, 1, 2.

## Runs (8, each once; parcels g03, g05, g09, g10; seed 42; 20,000 steps; 32 numbers a scan; all else as F16 of stage 330)
- **S, small matches (4 runs).** The usual T1-FLAIR match at weight 1, plus stage 420's own-scan small matches at total weight 4: 8 numbers a box, temperature .1, answers from a second look (the same scan moved again by its own shift and turn) at the 8 mm layer, here the third convolution (64 channels, cells of 8 mm). **Boxes: 16 of the parcel's own**, k-means on voxel places only (seed 426), about 21 mm wide like the whole-brain boxes. Stage 212's boxes are not used: a parcel cuts through 30 to 35 of them, leaves only 7 to 9 whole and many slivers.
- **T, fine-detail task (4 runs).** The usual match, plus one straight line a scan type from the standardised code that must say its own scan's **16** loudest fine-detail patterns, worked out from the moved picture; mean squared error, T1's and FLAIR's added, weight 4; thrown away after training.
  - 16 for 32 numbers is L2's own proportion (256 for 512).
  - The seven maps and their sizes in mm are L2's (1.4, 2.8, 5.6 mm; averaged over 5 mm; a place every 4 mm), on the 1 mm picture.
  - Averages only over places 6 mm or more from a neighbouring parcel, because the cut itself looks like a strong edge there. The brain's own outer surface stays in.
  - Averages, spreads and patterns from the 1,121 training people only, 8 random moves each, drawn as in training. Patterns: the loudest of each person's mean over the 8 moves, among those where people make up at least half of the variance of single moved scans; each scaled to spread 1 over single moved scans. If fewer than 16 qualify for a scan type, those that do are used, down to 8, and the number is reported. Below 8 for either scan type, that parcel is not trained and T is not read. Decided from training people only.
(In the first brief these were called arms M and D. Renamed: the shared reader takes block names that begin with "m" for one scan, and D is the memorising number.)

## Reading
Stage 384's reader, as in stage 416: 253 measures, families alike, both scans, 272 people, 1,000 resamples. Reference P20 = saved F16, seed 42, step 20,000; Y = largest difference between two of its three copies (.0132). Codes at step 20,000 only.
**Each arm against P20. "HELPS"** if the gain is at least .015, its 95% interval lies above 0, and it is larger than Y. **"no gain worth having"** if the interval's upper end is below .015. Otherwise **"can't tell"**.
**Each arm gets its own verdict, and the verdict text says that there were two chances.** "No gain worth having" speaks about these four parcels and one copy only.
**Last line.** "PILOT PASSES" if an arm HELPS: then all 16 parcels, more copies and the same addition in the parcel autoencoder are put to Natalia. Otherwise "PILOT DOES NOT PASS".

**Described only:** each arm against the mean of the three saved copies; one scan; own parts and their faintest third; hippocampus volume; 12 medial temporal measures; thickness; lesion load; bias left, both adjustments (the readings beside each bias must equal the both-scan readings); each parcel alone; S against T; memorising as in stage 416; people matched, loss on new people and directions in use by step; the usual match on held-out people; how well the small matches and the fine-detail task are solved on training and on held-out people, so that "didn't help" can be told from "wasn't learned".

## Gates
- **G1, before anything is sent, on made-up data:** with both additions off the trainer gives F16's trainer's weights at steps 0, 10, 20, 30; a stopped run ends as an unbroken one.
- **G2, each run:** DONE, 11 evaluations, all finite; settings equal F16's but for the addition; at step 0 new people matched within .01 and loss on new people within .005 of F16's (checked again as each job's first step: the job stops if it fails); the usual training loss at least halves.
- **G3:** every export holds P20's people in P20's order. **G4:** nothing that leaves the cluster holds a subject ID.
- **G5, arm T, before training:** on 20 training scans the card's numbers equal the slow version's (r at least .99), and at least 8 patterns meet the people's-share line in each scan type. If not, that parcel is not trained and T is not read.
- **G6:** the reader gives stage 384's reading of the 16 regions again within 1e-4.
An arm with a failed run is not read; the other is.

## Hours
At most 11 GPU hours with rehearsals: S stops for good at 21,000 s, T at 17,500 s, over all their starts; a stopped run goes on from its last save, and time before the stop counts. If the rehearsal's measured speed puts the two arms above 11 hours in all, nothing is sent. A failed job is not sent again without a new yes.

## Limits, named beforehand
- One copy, 4 of 16 parcels, no autoencoder: no claim of an edge for contrastive. Two arms are two chances. The same 272 people have judged many stages.
- P20 is the best of F16's three copies, so the comparison leans against the arms.
- The seed's start and moves are F16's, but the batches (look-alikes by the current code) drift apart, so training luck is not removed.
- 16 boxes share the weight that 256 shared, so each box counts more. The small matches may crowd a 32-number code: the usual match is described beside it.
- Fine detail follows a scanner's sharpness and noise, and FreeSurfer reads the same T1: a gain is not proof of more anatomy.
