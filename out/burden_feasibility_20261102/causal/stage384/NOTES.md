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

## Added 28 Dec 06:09 GMT, before any result; described only, no word (the coordinator's request; the rules above are unchanged)

- **The finer whole-brain network** (stage 273, 2 mm, saved codes at step 20,000, three copies) against the network it was made from (stage 267's): alone, beside the public features, and beside our 16 region codes.
- **Eight looks averaged:** the 16 region codes of contrastive seed 42 and autoencoder seed 42 as the mean over 8 looks at each scan, each moved as in training (up to 3 mm, 3 degrees, fixed seed). Left out if the GPU job is short of time.
- **Averaged weights:** for contrastive seeds 42, 1, 2 and autoencoder seed 42, one network a region whose weights are the mean of the checkpoints at 12,000 to 20,000 steps (no normalisation layers, so nothing to re-estimate); its codes beside the codes in use, and with S.
- **The layer against the untrained network's layer** (Wc and Wa minus Wu, full length) is shown right beside question 4.
- **Bias job, check:** the bias of Rc must repeat stage 371's within .0005 on every measure, or nothing is read.

## 28 Dec 06:43, a mistake in a check, found before any result

The GPU job stopped after 5 minutes at gate G2: the first team's SimCLR, run again on 32 people, differed from stage 256's saved features by 4.8e-03 of a channel's spread (allowed 1e-03). Stage 256 saved them in half precision, and that rounding alone moves a number by up to 5 to 7e-03 (the coordinator's count). The gap is now counted beyond half a rounding step of the saved number; the allowance and the rules' text do not change. The rehearsal's made-up file was in full precision, so it could not show this; it is in half precision now. No number of any question had been computed. The layers and averaged-weight codes were already saved (G3 passed, largest gap 2.4e-06) and are kept; the 283 seconds used count towards the same limit.

## 28 Dec 07:11, rehearsals

All three job scripts ran start to end on made-up data (trial384r.sh, world384.py, world384r.py). The bias rehearsal first failed its own check because the made-up reference used 20 studies a measure and the worker processes the real 100; with both at 20 it passes. The reader on saved products matches stage 371's own reader within 4e-13 at 300 to 2,560 numbers (test_reader384.py). Waiting for Natalia's yes to restart the GPU job (burden-s384-export2).

## 28 Dec 08:44, restart

Natalia, 08:44:28 GMT, on the card about the restart: "Restart it once". Submitted once as burden-s384-export2; if anything stops, nothing is submitted again without a new yes.

## 28 Dec 10:09, the repair: two checks were wrong (written AFTER the first numbers were seen, before the repair runs)

The reading job ended 10:03 GMT. **By the frozen rules nothing counts yet: check G6 fails.** Four of five questions agree between the two programs within 3e-13; the layer question does not (+.0138 against -.0011; "can't tell" in both). The first numbers (`back/result.json`) were seen and sent to the project's assistant as provisional.

**What was wrong**
1. *The recount of the layer (G6).* In the layers, cells where few people have brain are held within 20 SD. That moves their mean off zero. `recount384.py` took the mean of every column for zero, so it counted the mean twice in its leave-one-out error and chose other penalties. The first program centres the columns itself. On made-up numbers with such cells: .303 (first program) against .292 (recount); with the columns centred again .303, distance 3e-06.
2. *The scanner check.* Scanner, field strength, site, protocol, brain mask, age and sex (60 columns) were taken out of codes and measures, and the penalty was then chosen by the usual leave-one-out error on those same people. That error does not know that 60 directions are gone from both sides. With more numbers than people it falls to zero as the penalty does, so the reader copies its people (our codes read R2 of about -1.4). Those numbers are void.

**What changes (`repair384.py`)**
1. The recount centres its columns again after the hold. Nothing else in it changes. The limit stays .001.
2. The 60 columns become part of the model, without a penalty, in both steps of the reader. **The penalty is judged by an exact leave-one-out error of the whole model:** for each person left out, the covariates' effect and the code's effect are both fitted without that person (the closed form counts the covariates' leverage). The width of the kernel is chosen the same way. Column means and spreads still come from all the people of the outer fold's fitting part, as everywhere in this reader. The five outer folds stay: the 272 are never among the people fitted on.
   On made-up numbers (634 people fitted on, 158 read, 60 columns): the first check read -.63 where the truth allows about .21 and -1.50 where the code holds nothing; the repair .215 and -.008; choosing on five inner folds, with the covariates fitted again inside each, gives .214 and -.009.

**What stays as frozen:** the questions, lines, intervals and words, and the rule of the scanner check: if the interval then reaches 0, "may be the scanner". A question under its line stays under its line, whatever the check says.

**Job:** `job_repair384.sh`, one CPU job, sent by `go_repair384.sh`. Rehearsed start to end on made-up people (23 s). It writes new files (`fits2`, `cov2`, `again2.json`, `result2.json`) and leaves the first ones. It waits for Natalia's yes, and the project's assistant sends it.

## 28 Dec, results of the reading job, after the repair

Natalia, 10:30:36 GMT, on the card "Run one more short processor job to repeat the two checks that failed?": "Run it once". Sent once by the project's assistant (10:31, ended 10:41, log `repair_wait.log`). **The recount agrees within 4e-08 on all five questions (`again2.json`), so G4, G5 and G6 pass and the readings count.** Numbers: `result2.json`. Both scans, 272 people read, 95% interval for S and 98.75% for the others; the last column has scanner, age and sex taken out.

| Question | Gain in R2 | Line | Word | Scanner check |
|---|---|---|---|---|
| S raises (Rc + SimCLR against Rc + a second copy) | +.056 [.048, .063] | .02 | **passes** | +.055 [.037, .068] |
| V raises (Rc + the second public contrastive network) | +.031 [.017, .048] | .02 | **passes** | +.028 [.007, .042] |
| EDGE (contrastive + its public features minus autoencoder + its own) | +.0185 [.008, .030] | .02 | **can't tell** | +.021 [.007, .033] |
| PUBLIC ALONE (S, V minus M, D) | +.016 [.006, .025] | .01 | **passes** | +.028 [.016, .038] |
| LAYER (the wider layer minus the code) | +.014 [-.002, .032] | .02 | **can't tell** | +.014 [-.004, .035] |

- No question that passes may be the scanner. EDGE stays under its line, also where the check reads .021 (rule frozen in the repair section).
- **PUBLIC ALONE falls under half without the cortical thickness family** (+.005), so it is a gain in thickness, mostly SimCLR's.
- Public features added to both do not widen the lead: with the same public features Rc minus Ra is +.004 [-.002, .012]; the codes alone differ by +.020.
- S alone reads .409.
- The bias job's results follow.

## 28 Dec, results of the bias job (ended 11:12 GMT, `back/bias.json`)

Its check passes: the bias of our codes repeats stage 371's within 2.4e-09 on every measure. Bias left over the 253 measures, gentler adjustment, both scans; line .02.

| Question | Bias left | Less bias by | Word | Usual adjustment | One scan |
|---|---|---|---|---|---|
| S raises (against a second copy) | .329 against .374 | .044 [.039, .050] | **less bias** | .030, less bias | .033, less bias |
| V raises | .348 against .374 | .025 [.020, .033] | **less bias** | .017, can't tell | .018, can't tell |
| PUBLIC ALONE (S, V against M, D) | .351 against .360 | .009 [.005, .014] | **no gain worth having** | .007, no gain | .009, no gain |

- S helps in every family (.023 to .097, most in thickness) and .028 without thickness; for the hippocampus and lesion load it can't be told, for the ventricles there is no gain worth having.
- PUBLIC ALONE gains in thickness only (.030); without it .002.
- For scale: our codes alone leave .377, SimCLR's features alone .341. So most of what our codes and SimCLR do together comes from SimCLR.
