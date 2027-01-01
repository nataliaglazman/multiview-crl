# Stage 382: does swapping a small cube between people make contrastive keep faint signs, with both scans?

**Approval.** 27 Dec 2026, 23:06 GMT: Natalia chose "Run the small pilot" on the card "Try the cube swap on our scans with a small pilot?". The option read: "Rules first. Then 3 training runs at 2 mm on the scans with drawn spots, about 3 GPU hours, and CPU jobs to read them with both scans." Covered: three GPU runs of 20,000 steps and the CPU jobs that read them. **Not covered:** more seeds or longer runs, other cube settings, an autoencoder with swaps, region codes, 1 mm, commits, pushes. Other sessions' files and jobs are left alone.

## Rules (written 27 Dec 2026, 23:15 GMT, before any code, job or result of this stage)

**Idea.** The network matches T1 to FLAIR almost perfectly from the large anatomy, so faint details earn it nothing. In half of every training batch we therefore make people who differ only inside one small cube.

**The swap, fixed now.** Batches stay 32 people chosen as today (an anchor and its 31 nearest by the current code, rebuilt every 500 steps).
- Rows 1 to 16 stay as they are.
- Rows 17 to 32 become 4 groups of 4. Each group takes one person (rows 17 to 20 of the batch) and one cube. Each of its 4 rows is that person with the cube replaced, in T1 and in FLAIR, by the same cube of another training person: 16 different donors, none of them in the batch.
- All 4 rows of a group have the same cube, so the edge of the cube is the same in all four and gives nothing away. Only what is inside can tell them apart.
- Cube side: 8, 12, 16 or 24 voxels of 2 mm (16 to 48 mm), drawn with equal chance for each group. Place: drawn with equal chance from all places where at least 75% of the cube is brain on average over the training people.
- The swap comes before the usual small shifts and turns, which stay separate for T1 and FLAIR. It has its own random stream (seed + 6), so batches, shifts and turns are those of the run without swaps as long as the code-based batches agree.
- Loss, temperature, learning rate, network, width (512), 20,000 steps: as in stage 364's contrastive runs.

**Runs.** 32 spots at real contrast (stage 355's scans), seeds 1, 2 and 3. Partners, already trained: stage 364's contrastive runs and autoencoders of the same seeds. Nothing else is trained.

**Main reading: both scans, T1 and FLAIR codes side by side, step 20,000, for every model.**

**Question 1. Does the swap make contrastive keep more of the faint sign?** Read of the drawn amount's own part given brain volume, in the 431 new people, exactly as in stages 355 and 364 but from both codes side by side. Gap = mean over the three seeds of swap minus plain contrastive, paired by seed; interval as in stage 364.
- "The swap helps": gap at least .10, interval above 0, ahead in all three seeds.
- "The swap hurts": the mirror image.
- "No difference that counts": the whole interval within -.10 and .10.
- "Cannot tell": anything else.

**Question 2. Does the swap change the bias left by real brain measures?** Stage 371's method, unchanged: 253 FreeSurfer measures, 982 people, scored on the 272, gentler adjustment, mean of the four family means, both codes side by side, middle of three runs, 1,000 draws of people and runs. Swap against plain contrastive, both from the scans with spots. Stage 371's words and line (.02).

**Question 3. The edge itself: swap against the autoencoder, both scans.** The same two numbers with the same lines (Question 1's words read "contrastive with swaps leads" and "the autoencoder leads"). Plain contrastive against the autoencoder is shown beside it, from the saved codes.

**What follows.**
- "Go on" needs both: Question 1 says "the swap helps", and in Question 2 the swap does not leave clearly more bias (not: at least .01 more with the interval above 0). Then a next step may be proposed to Natalia, with its cost.
- Anything else: stop. No more tries to improve contrastive for this paper.

**Described only, no word:** one scan at a time; the two contrastive codes averaged; reading (R2) of the 253 measures; the six ventricle measures, the temporal horns, the hippocampus, the deep grey matter and the cortex, each for all three models; every saved step for Question 1; matching of whole scans in new people; and **matching of swapped cubes in new people** (batches built as in training from people never trained on, share of right matches among the 4 rows of a group, chance 1 in 4) for the swap and the plain runs, by cube size. The last one says whether the network learned the harder task at all.

**Gates, before any gap is opened.** (1) The scans are stage 355's by checksum. (2) Each new run's settings equal its partner's but for the swap. (3) With the swap switched off, the changed trainer gives the same losses and weights as stage 301's on made-up scans. (4) Training losses are finite and at least halve. (5) Stage 364's saved one-scan reads repeat within 1e-6. (6) One of stage 371's saved codes repeats its bias within 1e-6. (7) A second program agrees within 1e-6 with the same words. If one fails, nothing is read.

**A run that fails is not replaced.** Nothing is added or dropped after results are seen.

**Expected (mine, before any result).** Question 1 "the swap helps" 35%. Question 2 less bias by at least .02 10%, clear but small 20%, clearly more bias 15%. Plain contrastive ahead of the autoencoder on the spots with both scans 85%.

**Known limits.** The spots are drawn, and all 32 carry the same amount. The same 431 and 272 people have judged many stages. The autoencoder does not get swapped scans; on made-up numbers that hardly helped it (.09 to .14). Three runs a model.

## Why this design (made-up numbers, 27 Dec, no brain scans)

Two faint signs, 1,121 made-up people, both views read, mean of two to five runs. With the trainer's own loss and its batches of similar people the swap still helps, but less than against random batches.

| Training | 4,000 steps | 12,000 steps |
|---|---|---|
| Random batches | .11 | |
| Batches of similar people (what our ADNI models use) | .24 | .52 |
| Half of the batch swapped, 4 groups of 4, as above | .41 | |
| Half of the batch swapped, each person beside its own swapped copy | .42 | .69 |
| Every second step only swapped people | .37 | .71 |
| Autoencoder | .08 | |

The groups of 4 were chosen because a person beside its own swapped copy could be told apart by the edge of the cube alone.

## How I carry them out (written 27 Dec 2026, 23:28 GMT, before any job, any training on real scans and any read)

The rules above are frozen in rules_frozen.md (sha256 b79ef1d5a247). They were saved at 23:14 GMT by this PC's clock. They leave these choices open:

- **Places for a cube.** Counted in whole numbers (how many of the 1,121 training people have a T1 voxel that is not 0), so every machine finds the same places. The trainer prints how many there are per side.
- **Donors.** Drawn from all training people outside the batch; the 16 differ. Two groups can by chance get the same side and place.
- **"Settings equal" (gate 2)** also asks that the network before training has its partner's held-out loss, within .001. All arguments must agree except the run folder and the swap.
- **"At least halve" (gate 4):** as in stage 364, the last logged loss against the one at step 50. Swapped people make the task harder, so this loss may stay well above the partner's.
- **Reader, both scans.** The 1,024 numbers and brain volume in one block, the settings chosen as in stages 355 and 364.
- **Question 1's words** need no comparison with the untrained networks (stage 364's did); the untrained reads are step 0 of "every saved step". For question 3 a lead of plain contrastive over the autoencoder would read "contrastive leads".
- **The two codes averaged:** as in stage 328, each unit is standardized in each scan on the training people, then the two are averaged.
- **Averaged and one-scan gaps** are printed with the interval but no word.
- **Gate 6** scores stage 371's contrastive code (Se, seeds 42, 1, 2) again, both scans, all 253 measures. The bias with nothing adjusted must also be the same for every code.
- **Stage 371's words** need its line (.02) and its interval; "clearly more bias" for "Go on" is the gap alone, at least .01 with the interval on that side. Near-twins are not grouped (stage 371 did that for its first question only, and it moved nothing).
- **Groups.** Six ventricles: both lateral, both inferior lateral (the temporal horns), third, fourth. Deep grey matter: thalamus, caudate, putamen, pallidum and accumbens of both sides. The hippocampus: both sides. The cortex: area, volume and thickness counting alike.
- **Matching of swapped cubes.** 400 batches from the 431 new people. The 31 nearest are found with the plain partner's final code, so both networks see the same scans; cubes, donors, shifts and turns come from fixed seeds (382, 383). Codes are standardized within the batch, as the loss does, T1 to FLAIR and back.
- **CPU jobs: two.** "early" reads what needs no new run and prints no number; "late" waits for all three runs. A gap is computed only when gates 2 and 4 to 6 pass, and gets its name only after gate 7.
- One trial setting differs from the real jobs: on made-up people the second program uses the same tolerance, so signals there are kept weak (stage 364's lesson).

## Log

- 28 Dec 2026, 00:16 GMT: the whole trial passed (mock382.log: three made-up worlds with known answers, every gate made to fail once). Two faults of the trial itself were fixed on the way: a table missing in the made-up folder, and a rounding slip in test_cubes382.py. auto382.sh then submitted swap_32_s1 (00:16:42), swap_32_s2 (00:16:48) and the early CPU job (00:16:53).
- 00:17 GMT: run 1 trains on a V100. Allowed places for a cube, by side: 8: 146,912, 12: 132,974, 16: 118,412, 24: 89,402. The network before training matches 0.856 of the validation people, as its partner's.
- 01:10 GMT: swap_32_s3 submitted by itself; all three runs trained in one go on V100s. 02:06: late CPU job; 02:36 done. `runai list` left these jobs out at 01:11 while they ran.

## Result (read 28 Dec 2026, 02:41 GMT; out/amount.txt, out/bias.txt, out/logs/recount.log)

**Stop. The swap did not make contrastive keep more of the drawn spots with both scans, and it left clearly more bias over the 253 measures.** All seven gates pass (gate 5 4.4e-16, gate 6 2.3e-15; the second program agrees to 9.5e-14 with the same words).

| both scans side by side, step 20,000 | gap | word |
|---|---|---|
| Q1, drawn amount, swap - plain | -.070 [-.176, +.036], seeds -.051, -.062, -.098 | cannot tell |
| Q2, bias, swap against plain | .033 more [.023, .041] | real difference, the swap leaves more |
| Q3, drawn amount, swap - autoencoder | +.036 [-.045, +.117] | cannot tell |
| Q3, bias, swap against autoencoder | .037 more [.028, .049] | real difference, the swap leaves more |
| beside, drawn amount, plain - autoencoder | +.106 [-.003, +.215] | cannot tell |
| beside, bias, plain against autoencoder | .004 more [-.004, .016] | no difference that counts |

- Reads of the amount: swap .026, plain .096, autoencoder -.010. FLAIR alone .050, .303, .005; T1 alone none of the three.
- Where the extra bias lies: the cortex (.498 against .457; gap .041 [.030, .051]). Ventricles, temporal horns and hippocampus: no clear change.
- Did it learn the harder task? A little: right matches of swapped cubes in new people .517 against .476 for the plain runs (chance .25); at 16 mm .298 against .282. Whole scans are matched as well as before (.998 to 1).
- Training loss at the end about 1.0 against the partner's .005.

**Limits seen after the result (described only).** Both scans read worse than FLAIR alone for plain contrastive (.096 against .303). The rules fixed one reader for all 1,024 numbers, and T1, which holds nothing of the spots, adds noise there; so question 1 is a weak test of what the two codes hold together.
FLAIR alone does not rescue the swap (-.253 [-.517, +.011]). Three seeds, one setting of the swap, 20,000 steps.

**28 Dec 2026, 05:24 GMT, after the result:** the user overruled the "stop" in these rules (05:23 GMT: "No you have to find a way to improve the contrastive readings"). The verdict on the swap stands.
