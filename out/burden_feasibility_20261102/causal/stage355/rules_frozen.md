# Stage 355: planted spots of known strength in the 2 mm ADNI scans (the paper's experiment 8): a check, then a pilot

**Status:** rules written 26 December 2026, before any of this stage's code, jobs or results. The words in "Rules" are the brief of the project's assistant (26 Dec 2026, 19:40 GMT), with N = 355.

**Approval.** On 26 December 2026, 19:39 GMT, the user (Natalia) chose "Check and pilot first" on the card "Start the planted-spot test in the ADNI scans?". The card said: "A CPU check, then up to 8 training runs, about 8.5 GPU hours. I
ask again before the 12 main runs." Covered: CPU jobs for the check and the scoring, and at most 8 GPU runs of 20,000 steps. **Not covered:** the main test, longer runs, more seeds, commits, pushes. Other sessions' files and jobs are not
touched. The pilot is prepared here and NOT submitted before the check has been reported.

Every report says that stage 340's single 3 mm spot stopped twice, and that in stage 345 none of 20 region networks kept four 3 mm spots at 1 mm.

## Rules

### Part 1, the CPU check

1. **Contrast of real lesions about 8 mm wide:** stage 340's `lesions` on the 1,121 training people's 1 mm scans, with groups of 134 to 536 voxels (half to twice an 8 mm ball, 268 mm3) in place of 8 to 60. Per person the median, then the
   median over people, for FLAIR and T1. Quartiles and how many people have one are saved, and the T1 white-matter spread. **RULE:** if at least 100 people have such a lesion, these two medians are the full amounts; otherwise stage 340's
   (T1 -.2193, FLAIR +.8947). Fixed before anything is trained.
2. **Places:** 8 mm balls, all 32 centres drawn once (seed 355), at least 10 mm apart (centre to centre), with every voxel within 5 mm of the centre white matter in at least 95% of training people (then 90%, then 85%). A fixed random order;
   the sets are nested: the first 4, 8, 16, 32. If even 85% has no room for 32: **STOP** and say how many fit.
3. **Drawing:** each voxel weighted by its share inside the ball, made at 1 mm. The 2 mm scans must equal what the procedure that made `adni/bank_n4_96` gives from 1 mm scans with the spots in. A person's spot = full amount x p, p = the
   normal CDF of the standardized (.6 brain volume + .8 own part), the own part drawn with seed 355, the same p in all spots and in both scans.
4. **Labelled reader,** 2 mm scans, at 0, 4, 8, 16 and 32 spots: stage 343's reader (mean cube, each cube, whole brain; brain volume a free term), fitted on the 1,121, scored on the 431. **RULE:** a strength goes on to the pilot only if the
   own part reads at least .60 in BOTH T1 and FLAIR. If none does, **STOP**.
5. **Gates:** nothing outside the spots changes; with 0 spots the reader gets at most .05 in both scans; a second program gives the same reads within .001.

Described only: the total volume at each strength in mL (268 mm3 a spot).

### Part 2, the pilot (prepared, not submitted)

- One contrastive run (stage 333's command) and one autoencoder run per strength that passed, seed 42, 20,000 steps, whole brain, 512 units, on banks with the spots. The autoencoder uses the set-up that stage 353's round 1 chooses, at
  20,000 steps, so its runs wait for that choice; contrastive does not wait.
- **Read:** stage 345's reader on the codes, the own part given brain volume, scored on the 431, at step 20,000; every saved step described. A pair's **gap** = contrastive minus autoencoder, each at the lower of T1 and FLAIR.
- **Order:** the pair at the largest passing strength first. If contrastive reads under .30 there in either scan, no weaker strength is trained; one pair at 4 times the contrast (same places, that number of spots) runs instead, and the pilot
  ends. Otherwise the other strengths run.
- **Pick:** the strength with the largest gap among those where contrastive reads at least .30 in both scans. **STOP** if no gap reaches .10.
- **Gates:** S and Q (stages 333 and 344, no spots) read the amount at most .05; untrained networks don't keep it; training loss at least halves; a second program agrees within 1e-6.
- At most 8 runs in all, and at most two of this stage's GPU jobs at once; none while a job of stage 350, 352 or 353 is waiting.

## How `adni/bank_n4_96` was made (read from adni_bank.py and both banks' bank_meta.json, before any code)

Both banks come from the same skull-stripped scans on one 1 mm grid, by the same steps: N4 bias correction inside the brain; then, for 2 mm only, the mean over the brain voxels of each 2 x 2 x 2 block (a block is brain if at least 4 of its 8
voxels are); then a centre box; then **each scan is shifted and scaled to mean 0 and SD 1 over its own brain voxels, at its own resolution**, stored as float16. So for one scan, 2 mm = a x (block mean of the 1 mm bank's scan) + b, with one a and
one b per scan. 2 mm voxel i covers 1 mm voxels 2i - 1 and 2i on axes 1 and 3, 2i and 2i + 1 on axis 2.

## Where the rules leave something open or cannot hold word for word (written before any code)

1. **"Equal to the procedure" and "nothing outside the spots changes" cannot both hold to the letter.** The procedure's last step divides by the scan's own SD. Run again with the spots in, it would shift and scale the whole brain a little,
   by an amount that follows p, so every voxel would change and the amount would leak outside the spots. **Used here: the scaling of the scan without spots is kept** (as stages 340, 343 and 345 did: spots added to scans already scaled). Then
   both rules hold, and the 2 mm scans equal the procedure's up to that one shift and scale per scan. Its size is measured and reported.
2. **How it is drawn:** in the 1 mm bank's units (the lesions are measured in them), the ball's shares are averaged over each block's brain voxels, times full amount x p, times that scan's a. a and b are fitted for each scan and must rebuild its
   2 mm scan at the spots within .01.
3. **"Drawn once" and packing.** A single random order that keeps places 10 mm apart can run out of room although 32 fit. As in stage 343, up to 300 random orders are tried (one generator, seed 355) and the first that holds 32 is used, its
   first 32 in the order drawn. If none does at 85%, the largest number found is reported.
4. **Cubes of the reader:** 7 x 7 x 7 voxels of 2 mm around each centre (3 mm beyond the ball, as in stage 343). Cubes of near places may share voxels; all spots carry the same p, so this gives nothing away. With 0 spots all 32 cubes are looked at.
   "Whole brain": every voxel that is brain in someone, in place of stage 343's region.
5. **The second program within .001** must use the same reader definition (same folds, mixes and strengths), written apart: its own spots drawn into the 1 mm scans, its own averaging, its own ridge. Stage 343's second program used another reader
   and agreed within .015 only.
6. **Lesions:** if a median has the wrong sign (T1 not darker, or FLAIR not brighter), nothing is used and I ask.
7. **Pilot, "untrained networks don't keep it":** the run's own network at step 0 reads under .30 in at least one scan. "S and Q": all three seeds of each, step 20,000. "Training loss": step 50 against the last, the loss that trains.
8. **Pilot, order:** the first run is the contrastive one at the largest strength; no other strength starts before it is read. If the pilot turns to 4 times the contrast, that pair is described and nothing is picked, because the pick is among the
   strengths that passed.

## Expected, before any run

- More than 100 people have a lesion this size: 85%. FLAIR stronger than .89 (1.0 to 1.6), T1 .3 to .6.
- 32 places fit at 85% or better: 60%. This is the likeliest stop.
- The reader: 4 spots pass in both scans 75%, 8 or more 95%.
- Pilot: contrastive reads at least .30 at the largest strength: 35%.
