# Stage 421: many small matches at 1 mm (whole brain)

Claimed 28 Dec 2026 21:44 GMT. Rules written and frozen before any training or reading of this stage; the time is in `frozen_at.txt`.
**Approved:** Natalia, 28 Dec 2026 21:42:43 GMT, on stage 415's many small matches: "Can we also run this on 1mm". The project's assistant had offered three networks at about 20 GPU hours, and set the limit: at most 24 GPU hours with crashed starts, and one CPU job. Not covered: own-scan answers at 1 mm, more seeds, other settings, a second try after a result.

## Question

At 2 mm, codes that must answer 256 small matches read .311 against .266 (one match) and .247 (autoencoder) (stage 415). Is that so at 1 mm, where our usual codes read more?

## The one change

Stage 276's 1 mm run exactly (whole scans of 192 voxels, five convolutions, 512 numbers a scan, seeds 42, 1, 2, look-alike batches of 32, T1 and FLAIR moved separately by up to 3 mm and 3 degrees, 20,000 steps, its own trainer), its usual T1-FLAIR match at weight 1, plus stage 415's small matches unchanged (`local415.py`): 256 boxes, 8 numbers a box, temperature .1, total weight 4, T1 asks FLAIR and FLAIR asks T1, gradient into both sides, heads' gradient limited by itself.

What follows from the size alone: the 8 mm layer is the third convolution here (the second at 2 mm), with 64 channels in place of 32, so the answers' heads are twice as wide; stage 212's boxes are drawn on the 1 mm grid (stage 406's function). A run is saved every 1,000 steps in place of 2,000, so that a stopped run loses less; that changes no number.

**The scans are not aligned with each other.** Each scan was registered to the template on its own: T1 and FLAIR are out of line by about 1.4 mm in the median and about 4 mm in the worst tenth (measured at the deep grey, stages 223 and 224). The partners here (`bank_n4_192`) and stage 333, 344 and 415's 2 mm runs (`bank_n4_96`) all use these unaligned scans, so each comparison is like for like. A box is about 21 mm wide (28 mm at its widest), and training moves each scan by up to 3 mm along each axis, so the misalignment is mostly within what the training makes the networks bear. Aligned scans exist at 2 mm only.

## The reading

As in stage 415: 253 FreeSurfer measures, four kinds counting alike, codes of both scans, the paper's reader, 982 people in five folds, scored on the 272 people that no network trained on; 95% interval over people and seeds. All codes at step 20,000: the new ones, the usual ones of the same seeds (stage 276) and the autoencoders (stages 313 and 344), as saved by stage 406.

**Rule.**
- **PASS** if both hold: ahead of the autoencoder by at least .03, interval above 0, all three pairs ahead; ahead of one match by at least .015, interval above 0.
- **DOES NOT PASS** if either lead is below its line.
- **CAN'T TELL** if both leads reach their lines but an interval or a pair does not agree.

Stage 400's caution holds: these are the same 272 people as always. One try: no other weight, box size or step after seeing this.

## Gates (if one fails, nothing is read)

- **P, in each training job:** weight 0 for 500 steps, the small matches computed all the same, gives the losses of stage 276's own run within .005 or 2%, and the same held-out loss before training within .002.
- **M:** those 500 steps also show the memory and the seconds a step. If the whole run would not fit the time left, it is not started.
- **T:** settings equal the partner's but for the small matches; 11 evaluations; finite; same start.
- **R1** people and codes as named; **R2** stage 406's readings of the six partner codes come out again within .0001; **R3** finite; **B1** stage 406's bias of one code within .0005.
- `recount421.py` counts the answer again without sharing code.

## Described only, no word depends on it

All six saved copies of each partner; the 16 region networks (stage 330); each scan alone; kinds of measures, lesion load, hippocampus, ventricles, own parts; bias left (stage 406's test); the small matches on validation people every 2,000 steps (early warning: under twice chance, .0625, at step 2,000); stage 420's prediction check, what the other scan doesn't show. That check is misled when a network has learned people by heart (found in stage 420 after its first result), so it says nothing about style here.

## Plain explanations, named before the results

Those of stage 415: more training signal in the early layers and not places; matches learned by heart; a code that is easier to read and doesn't hold more. Stage 420 tests at 2 mm whether the pairing of T1 with FLAIR matters; nothing here does. The convolutions before the 8 mm layer are three here, so the small matches train more of the network than at 2 mm.

## Cost

Three V100 jobs of 32 GB, about 6.5 to 7 hours each; each stops for good at 28,000 s over all its starts (23.3 hours together). Then one CPU job. The 2 mm runs of stage 420 go first, and no job is sent while one of the project's other threads waits for a graphics card.

## Another set of scans

`job_train421.sh` can train on another set of 1 mm scans: `S421_TAG` (a word of a-z and 0-9) goes into the names of runs, logs and folders, and `S421_BANK` names the set (default `adni/bank_n4_192` plus the tag). It needs the usual contrastive run on that set first, with the same tag in its name, because gates P and T read its log and report. This stage's own jobs set neither.
