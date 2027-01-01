# Stage 409: do the networks hold the 32 drawn ADNI spots in the layers before their code?

Rules, from the brief of the project's assistant (28 Dec 2026, 17:35 GMT) with its changes and answers of 17:36 GMT, before any number of this stage. No training. One cluster job, at most 1 GPU hour, sent only on Natalia's own words; if it stops, it isn't sent again.

**Question.** Do the saved whole-brain networks still hold the 32 drawn spots in the layers before their code, on ADNI scans?

**Data.** Stages 355 and 364 as they are: 2 mm scans with 32 drawn spots at the contrast of real lesions and at 4 times that; the same amounts (own part, given brain volume), 1,121 training people, 431 new people.

**Networks.** Contrastive 4 and autoencoder 4 at each contrast (seeds 1, 2, 3 of stage 364 and the pilot's 42), step 20,000; their step-0 networks (one per seed, shared by both models), on the scans of both contrasts.

**Layers**, each after its activation: the 3rd convolution (16 mm cells, 64 x 12^3 = 110,592 numbers, uncut); the last layer, the 4th convolution (32 mm cells, 13,824); the code (512). The 2nd convolution in small boxes is left out.

**Reader, for every arm: stage 364's** (score305.predict_blocks: ridge, then a Gaussian kernel on what is left, penalties chosen by leaving one person out among those it is fitted on), brain volume beside as one more number. T1 and FLAIR apart; both together described.
- Main way: stage 364's five folds over all 1,552 people, scored on the 431.
- Beside it, described only: the same reader fitted once on the 1,121, read on the 431.
- It is computed from the products between people (stage 384's kernel_of), which is the same reader. Arms with more than 2,048 numbers have the guard of stages 384 and 406, the same for every such arm and fold, against units that are the same for nearly everybody: numbers with a spread of 1e-6 or less among the people fitted on are left out; the rest is standardised on these people and cut at -20 and +20, for fitted and new people alike; standardised once more; then scaled to the total spread of 512 numbers. The same penalties. The codes (512 numbers) and the other short arms are read without the guard, as in stage 364.
- Whatever needs no amounts (networks, loudest patterns, the curve, the cubes' patterns and pairs, the scans' mean) is learned on the 1,121 only.

**MAIN QUESTION.** Contrastive, contrast of real lesions, 3rd convolution. The layer is named beforehand because stage 406 and the assistant's drawn parcels read best at that depth or resolution; no ADNI spot has been read from it.
- HOLDS: R2 of .40 or more from T1 and from FLAIR in at least 3 of the 4 networks.
- IN PART: not HOLDS, but .40 or more from FLAIR in at least 3 of 4.
- NO: anything else.

**SECOND QUESTION, is it learned?** Trained minus untrained (same seed) at that layer and contrast, mean of the two scans, mean of the 4 networks; people and networks drawn again 2,000 times. LEARNED: at least .05 and the 95% interval above 0. NOT SHOWN: anything else.

**THIRD QUESTION, without a network,** real contrast: the 512 loudest patterns of the whole scan (as many numbers as the code; each at the same spread, as the reader scales every number). HOLDS: .40 or more from T1 and from FLAIR. IN PART: from FLAIR only. NO: anything else.

**Described only, no word:**
1. right after the main question: the scan itself, all brain voxels, same reader, real contrast. If it reads T1 below .40, this is said beside the main question's word: "not from T1" is then a limit of what such a reader can find, not only of the network;
2. the last layer and the code, with the .40 line; the autoencoder; 4 times the contrast; 64 and 128 loudest patterns, and all three at natural size (random rotation);
3. stage 398's way without a network (its ADDENDUM.md point 6, scan size 96 in place of 64), real contrast: what the 64 loudest whole-brain patterns predict with a curve is taken out, then cubes of 16 voxels (32 mm) on two grids, 32 patterns a cube. Main version: the 2 loudest leftover patterns a cube, natural size. Beside it: the 2 and the 4 best shared pairs.

**Checks. If one of the first four fails, no word is given.**
- C1: the scans have stage 364's checksums; every program file its checksum.
- C2: 1,121 and 431 people, no overlap, the same order in every file.
- C3: every network gives its saved code again within .001 of a unit's spread, and the reader gives stage 364's and the pilot's R2 of the codes again within .0001 (steps 0 and 20,000).
- C4: with the amounts shuffled over the people, every arm reads below .05.
- C5, reported: how often a penalty sits at the edge of its grid.
- C6: a second program computes the three words again from the saved predictions.

**The assistant's forecast.** 3rd convolution, contrastive: about .75 from FLAIR and .35 from T1, so IN PART; the 512 patterns about the same; learned: not shown. Stage 398's way probably does not hold the ADNI spots, or only from FLAIR: in a cube of a real scan the folds are much louder than one spot, and the 32 spots add up only over the whole brain.

**Order in the job.** A quick pass over 8 people through every step; the main question with the untrained networks; the scan itself; the 512 patterns; then the rest. Everything is saved as it goes, on the cluster. No new network is begun in the last 10 of the 55 minutes, and the job stops by itself after 55 at the latest; what is missing then is named. If the cluster moves the job to another machine, it goes on with what is saved, and the time of all machines together counts. If the main question's arms are not whole, no word is given.

**What leaves the cluster:** group results only; no person's values, IDs or scans, also not in logs.

**Limits known beforehand.** The same 431 people, places and amounts as in stages 355 and 364. One of the four seeds is the pilot's. The spots are drawn, not real lesions. In the simulation the step-0 layer already held much of a spot, so holding is not the same as having learned.
