# Stage 398: does turning up the quiet parts of the scans bring back the faint factors? Rules

Rules by the project's assistant (its notes of 28 Dec 2026, 13:03 and 13:22 GMT), with how I carry them out. Frozen before any training. No network of this stage has been trained but two rehearsals of 20 and 500 steps on the processor, which nobody reads.

**Natalia's approval,** 28 Dec 2026, 13:21:38 GMT, on the card "Test turning up the quiet parts on simulated brains, then on ADNI scans?": "Both, one after the other". The card: "Tonight on the lab PC: landscapes and simulated brains, about 2.5 hours. Only if the missed spot comes back: 3 networks on ADNI scans with drawn spots, about 3 cluster GPU hours." Nothing else is approved.

## A. Simulated brains

**Question.** Does turning up the quiet parts bring back the spot that 0 of 20 whole-brain contrastive networks held in stage 302?

**The step** (`quiet398.py`), one set a scan type, learned without labels on the 2,000 training people only: m = the mean scan; patterns and their variances through the people-by-people matrix; changed scan = (x - m) with every pattern times (variance + .01 x the largest variance)^(-1/2). What a scan has outside the patterns gets the same formula with variance 0. Voxels that are 0 in every training scan stay 0. Then one number a scan type brings the overall spread of the training scans back to that of the unchanged ones. **The .01 is fixed. No tuning, no mixing of people.**

**Everything else exactly as stage 302's arm Wr** (random batches, the arm of stage 394): the same people, network, 11 numbers, batches of 32, 20,000 steps, learning rate, random moves (up to 2 voxels and 3 degrees, by the same `jitter`, AFTER the step), checkpoints every 2,000 steps, reader, 1,000 test people. **Five networks, seeds 6 to 10,** the arm's first five; each starts from the same untrained network as its partner in Wr.

**Rule.** A network holds the spot if the spot's own part reads R2 .40 or more in T1 and in FLAIR at step 20,000 (stage 302's bar and reader).
- **3 or more of 5: "comes back".** Only then the ADNI step (part C). For scale: 3 of 5 against Wr's 0 of 10 gives p = .022 (Fisher, one side).
- **1 or 2: "in some runs". 0: "doesn't come back".** In both cases I stop and tell Natalia.

**Always beside it, no pass line:** the other seven own parts against the same seeds of Wr; how well T1 and FLAIR codes match in training people and in new people, and the held-out loss, against Wr's; the spot, the matching and the losses at every kept checkpoint (2,000 to 20,000), to see whether the spot is held early and lost later. **The verdict uses step 20,000 only.**

**Checks; if one fails, nothing is read.** Untrained networks on the changed scans hold the spot in 0 of 5. Every run ends in DONE after step 20,000 and its loss at least halves from step 50. Its settings are its partner's but for the scans and the run's name. Stage 302's readings of the five partners come out again within 1e-6. A run that stops is started once more from the beginning.

## B. The drawn landscapes, after A

Stage 341's recipe unchanged: contrastive, 11 numbers, random batches, 50,000 steps, seeds 1 to 10. Disc and stripes, each at 5% and at 2% contrast: four settings, 40 runs. The same step on the pictures, one set a look and setting, learned on 10,000 scenes that no run trains on and nobody is tested on (kind "calibrate", seed 398), with **.001 in place of .01**, fixed.

**Rule, for each of the four settings by itself: "passes" if 8 or more of 10 runs keep the faint factor** (own part R2 .40 or more from both looks, 1,000 held-out scenes, step 50,000). Beside it: the other factors, the median by step, held-out loss and matching, next to stage 341's runs of the same seeds and scenes.

**Known before:** as drawn, stage 341 kept the disc in 4 and the stripes in 6 of 10 at 5%, and both in 0 of 10 at 2%. At 5% a pass is therefore a small step (10 of 10 were kept by 100,000 steps); 2% is the real test.

## C. ADNI, only after "comes back" in A

Rules of its own, written and sent to the project's assistant before any cluster job. Stage 364's set-up at real contrast, unchanged but for the step; patterns from the 1,121 training people, on the scans with the spots drawn in; one CPU job and three contrastive networks (stage 364's seeds 1, 2, 3). Keeps the spots: R2 .40 or more in both scans at step 20,000 in the 431 new people. 3 of 3 "comes back", 2 of 3 "in most runs", else "doesn't". A job that stops isn't sent again without a new yes. Only group results leave the cluster.

## Limits known beforehand

1. **The step does two things: it takes the mean scan out and turns the quiet patterns up.** Stage 302's networks saw scans with the mean. So a pass belongs to the two together until a control with the mean taken out alone has run, which is not approved. Stage 394's networks also see scans without the mean (and without the first code's patterns); if they miss the spot, that speaks against the mean being the reason.
2. **Training people and new people get different scans.** 2,000 scans cannot span 84,783 voxels: what lies outside the patterns is nothing in training people but 1.3% of the variation in new ones before the step and 10% after it. This is one way to learn training people by heart. From drawn pictures (the project's assistant): whitened against as drawn, mean of seven sizes, 1,121 people .47 / .40, 300 people .39 / .42, 100 people .31 / .47.
3. The .01 and .001 come from the assistant's trials on drawn pictures; part B is therefore less of a surprise than part A.
4. One spot, one strength, one bank, five runs. With a true rate of 1 in 2, "3 or more of 5" comes out half the time.

## Checked before freezing (processor; `zero.log`, `build.log`, `sizes.log`, `sizes_landscapes.log`)

- With the exponent 0 **and the mean put back**, every voxel of all 3,400 people in both scan types is the old one, byte for byte, also as the trainer loads it, but for 4 voxels in all that are brain in one test scan and in no training scan (the rule sets them to 0). Without the mean put back the result is x - m. The landscapes come back number for number.
- One SD of the spot's own part changes a new person's scan by 1.0% of what one SD of the loudest factor (brain size) does in T1, 1.6% in FLAIR. **After the step 6.3% and 10.2%.** Against everything that differs between people: 2.8 and 2.9 times as much as before.
- Landscapes, against the loudest factor (painted / ink): disc at 5% 2.5% / 1.0% before, 24.6% / 24.2% after; stripes at 5% 3.1% / 2.0% before, 20.2% / 43.5% after; disc at 2% 1.0% / .4% before, 10.1% / 10.0% after; stripes at 2% 1.2% / .8% before, 8.2% / 19.2% after.

**Expected (low confidence):** A "comes back" 40%, "in some runs" 20%, "doesn't" 40%. B passes at 5% 90%, at 2% 70%.
