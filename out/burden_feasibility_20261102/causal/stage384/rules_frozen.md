# Stage 384: can contrastive's readings be raised without training?

Claimed 28 Dec 2026 05:45 GMT. Natalia approved one GPU job (up to 3 h) and two CPU jobs (up to 5 h each) at 05:42 ("Run the three jobs"); no training.

## Rules (28 Dec 2026, written before any scoring code of this stage and before any of its numbers)

**The question.** Can contrastive's readings be raised without training: by a public contrastive network's features beside our 16 region codes, or by reading the layer just before our codes? And is that an edge of contrastive learning, or does the autoencoder gain as much from the same help?

**Already known, on these same 272 people** (stage 376): the first team's public SimCLR beside the 16 contrastive codes reads .364 with both scans, against .322 for a second copy. So part 1 below is a confirmation for SimCLR, not a discovery.

**Codes** (1 mm; numbers per scan)

| name | what | numbers |
|---|---|---|
| Rc | our 16 region contrastive codes, stage 330, seeds 42, 1, 2 | 512 |
| Ra | the same 16 regions by the autoencoder, stage 352, seed 42, at the contrastive run's step | 512 |
| Wc, Wa, Wu | the layer just before those codes (13,824 numbers a region): contrastive seeds 42, 1, 2; autoencoder seed 42; untrained seed 42 | 221,184 |
| S, V, M, D | frozen features of four public networks from one benchmark by one team (OpenMind: 114,000 head scans, no ADNI found): S SimCLR and V VoCo are contrastive, M MAE and D S3D rebuild hidden parts. 4 mm level, mean over each of 256 boxes, as stage 256 | 32,768 |
| U | the same network, random weights (the floor) | 32,768 |
| O | the first team's SimCLR (stage 256's saved features) | 32,768 |

S, V, M, D, U, O are cut to 512 (top 32 components a region, fitted on the 1,121 training people, no label, stage 375's `public`). "Full" = not cut. Wc, Wa, Wu are also cut to 512 the same way.

**Reader: stages 371 and 376's, unchanged, for every code.** 982 people in five folds; ridge, then a Gaussian kernel on what is left; settings per measure by leaving one person out among the people it is fitted on. Scored on the 272 people no region network trained on. (The brief asked for settings chosen on the 710 only. Kept as stage 371, so that the numbers are comparable; nobody's own measures are used to read them.) Codes longer than 2,048 numbers are scaled to the total spread of a 512-number code, so the penalties mean the same. In the layers and the full-length public features, a column that is nearly constant among the people fitted on (SD under 1e-6) is dropped and scaled values are held within 20 SD (many cells lie where few people have brain).
**Score:** R2 over the 253 FreeSurfer measures, the four families alike, both scans side by side. One scan beside it.

**Part 1, confirmation. "Raises".** Gain of Rc + S over Rc + a second copy of Rc, and the same for V: each of the three copies in turn, middle of the three, 1,000 draws of people and copies. **Raises** if the gain is at least .02 and the interval is above 0. S is a confirmation (95%); V is new.

**Four new questions share one 5% error rate, so each gets a 98.75% interval:**

1. **V raises** (above).
2. **EDGE, the main question.** Mean of (Rc + S, Rc + V) minus mean of (Ra + M, Ra + D), seed 42, people drawn again. **Contrastive has an edge** if at least .02 and the interval is above 0. *Known beforehand:* the codes alone already differ by about .017 to .020 with both scans, so this can pass without the public features adding any edge. So a pass is worded by the 2 x 2 table below: "**the public features widen the lead**" only if question 3 also passes; otherwise "**the lead of our codes stays; the public features help both alike**".
3. **PUBLIC FEATURES ALONE.** Mean of S, V minus mean of M, D, each alone (512). **Contrastive reads better** if at least .01 and the interval is above 0. (.01 is stage 371's line for reading.)
4. **LAYER.** Wc minus Rc, three copies as in part 1, uncut. **The layer holds more** if at least .02 and the interval is above 0. If it passes but the layer cut to 512 is not above Rc by at least .01 with its interval above 0, it is called "**needs the full length**" (cutting by largest spread drops faint directions, so a failed cut does not show that the count of numbers alone did it). Beside it: Wa minus Ra, and the untrained layer Wu at full length.

Any question that does not pass: "no gain worth having" if the interval's upper end is under its line, otherwise "can't tell".

**Scanner check, for every question that passes.** The same comparison with scanner, field strength, site, protocol, the brain mask's five columns, age and sex taken out of the measures and of the codes, learned in each fold on the people the reader is fitted on (stage 381's columns; people who have all of them). If the interval then reaches 0: "may be the scanner". A second look leaves out the cortical thickness family: reported beside, and named in the text if the gain falls under half.

**Second CPU job, bias.** For the arms of the questions that pass, and their controls: bias left over the 253 measures, stage 376's test unchanged, gentler adjustment (usual beside), line .02. If none passes, the job is not run.

**Described only, no word:** Rc + Ra (seed 42), and Rc + our 64 small regions (stage 330's, cut to 512 and at 2,048), each against Rc + a second copy; the 2 x 2 table (Rc or Ra) x (contrastive or rebuilding features), both ways across; Ra + public over Ra, beside Rc + public over Rc; U in the public features' place; S + V together beside Rc; full length; W + public; Wc with S; families, the 84 and the other 169, hippocampus, ventricles, lesion load; O; the two contrastive codes averaged.

**Gates. If one fails, nothing is compared.**
- G1: every network, code and feature file is the named one (checksums); the same people in the same order.
- G2: each public network gives on the cluster what it gives on this PC for a made-up volume, and here exactly what the official code gives; the first team's network, run again on 32 people, gives its saved features.
- G3: the layer times the last map's weights is the saved code (within .001 of a unit's spread), every region and scan.
- G4: this stage's way of reading (from products between people, so that joins can be made later) repeats stage 371's saved numbers for Rc, Ra and stage 376's for Rc + O, every one of the 253 measures within .0001.
- G5: a code beside the public features of other people (five shuffles) does not raise the reading by .01 on average.
- G6: the main numbers counted again by separate code.

**Limits known beforehand.** Two networks of each kind say little about contrastive learning in general; they differ in more than the loss (crop size, batch). Their makers say they are meant for fine-tuning, not as fixed features. One copy of Ra. The 272 people have judged many stages. A public network's gain is not our T1-FLAIR training getting better, and must not be written so. 710 of the 982 people trained our networks and not the public ones.

**Expected (low confidence).** S raises +.04 (90%), V +.03 (75%). Edge: about +.02, passes 45%. Public features alone: S above M (stage 257 read them so on two groups), V unknown; passes 45%. Layer uncut +.01 to +.02, passes 25%; mostly more numbers if it does. The autoencoder gains as much from public features as contrastive does (65%).
