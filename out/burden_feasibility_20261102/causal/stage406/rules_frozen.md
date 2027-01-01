# Stage 406: does contrastive's lead over the autoencoder hold on six pairs of whole-brain networks?

Natalia chose "Run both tests" on 28 Dec 2026, 15:48:31 GMT, on the card "Test contrastive's lead over the autoencoder on six saved pairs of networks?" ("No training. First the reading: about 25 GPU and 15 CPU minutes. Only if the lead holds, the bias too: about 45 CPU minutes. Rules first."). Nothing is trained. One try each. Group results only.

## Rules (written before any number of this stage; the coordinator's, 15:47 GMT)

**Networks.** The six contrastive and six autoencoder whole-brain networks at 1 mm (seeds 42, 1, 2, 3, 4, 5; stages 276, 313, 338). Main step: each autoencoder at its contrastive partner's step, as in stages 384 and 400. Described beside it: both at step 20,000, so that nobody can say that the step was picked by the contrastive loss or that the autoencoder was stopped early. Untrained: the true starts of these runs, rebuilt with the trainer's own draw.

**Readings**, both scans side by side: the codes; the last layer uncut; the 4 mm and the 8 mm layer averaged in stage 212's 256 whole boxes. Same reader, 253 measures with families alike, 710 to 272 people, as in stage 400. The 8 mm averages are the main layer, named now because stage 400 pointed to them.

**Question 1, does the lead hold?** Contrastive minus autoencoder at the 8 mm averages, mean of the six pairs, interval from drawing people and pairs again.
- HOLDS: at least +.02, interval above 0, and at least five of the six pairs above 0.
- DOES NOT HOLD: the interval's upper end is below +.02.
- CAN'T TELL: anything else.

**Question 2, do the codes hide part of the lead?** The lead at the 8 mm averages minus the lead in the codes. YES if its interval is above 0, otherwise can't tell. This doesn't decide anything else. Said plainly if the word for question 1 would be different at step 20,000.

**Described only:** the 4 mm averages and the last layer; the usual groups; trained minus untrained for both losses at each layer; seeds 42, 1, 2 and 3, 4, 5 apart; how often the penalty sits at the end of its grid, with one wider grid for the last layer.

**Question 3, the bias test**, a second CPU job, sent only if question 1 HOLDS: bias left over the 253 measures with the 8 mm averages uncut, both scans, contrastive against autoencoder, six pairs at the partner's step, the codes of both beside them. Stage 384's adjustments: the gentler one decides, the usual one beside it. Stage 384's line: LESS BIAS if contrastive leaves at least .02 less with the interval above 0; NO GAIN WORTH HAVING if the interval's upper end is below .02; else CAN'T TELL.

## Details

- Partner's steps: seed 42 16,000; 1 10,000; 2 12,000; 3 16,000; 4 12,000; 5 16,000 (the contrastive runs' own stops, stages 290 and 338).
- The 253 measures' mean is the mean of four families (volumes inside the brain, cortical area, volume, thickness). Interval: 2.5 to 97.5 % of 1,000 draws; each draws the 272 people (stage 384's draws) and the six pairs, with replacement, the same in every arm.
- Averages: every one of stage 212's 256 boxes, each cell weighted by the share of its cube inside the box. 256 x 64 numbers a scan at 8 mm, 256 x 32 at 4 mm, 13,824 in the last layer, 512 in the codes.
- The last layer is also read with 25 ridge penalties from 1e-7 to 1e5 (described).
- Starts: the trainer draws a network with two input channels at the run's seed and cuts one (stage 313's `ae_arm` and `cut_residual_channel`, called here). Stage 400's "untrained" networks were one-channel draws, not these runs' starts.
- Bias over the measures, resamples and studies: stage 384's program, 24 sets (8 mm and codes, two losses, six seeds).

**Gates**, each stops the job. E1 the averages are right on made-up maps (1e-5). E2 the same people in the same order in every file. E3 the 18 codes saved earlier (all at the partner's step; seeds 42, 1, 2 at step 20,000) come back from the weights within .001 of a unit's spread, and every checkpoint is of the step asked for. No code of seeds 3, 4, 5 at step 20,000 was ever saved: those six networks have only the check of the step. E4 finite. E5 the starts: no code was saved at step 0; the rebuilt starts must give the match between the two scans on the 275 validation people that both trainers logged at step 0 (within .001). R1 stage 384's and 400's people and measures. R2 the reader gives stage 371's readings of nine of these codes again (contrastive at both steps, autoencoder at step 20,000; seeds 42, 1, 2; every measure in every resample within 1e-4). B1 stage 371's bias of three contrastive codes comes back within 5e-4. No IDs in what comes back. A second program that shares no code recounts the words from the group results.

## Known before

The lead and the layer were first seen in stage 400 on the same 272 people, so this tests luck of one copy and the change from regions to whole brain, not luck of these people. Stage 400, regions, seed 42: contrastive minus autoencoder +.020 in the codes, +.046 in the last layer, +.052 at 4 mm, +.062 at 8 mm. Codes of these whole-brain networks were read before: stage 338 (192 measures, same scan: .298 against .248) and stage 371 (step 20,000, seeds 42, 1, 2). Their inner layers were not. Stage 384 read the last layer of stage 330's and 352's region networks only.
