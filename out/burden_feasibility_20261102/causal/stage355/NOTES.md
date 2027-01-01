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

---
Everything above this line is the rules as frozen in `rules_frozen.md` (sha256 c558a5ba77c5..., 19:43 GMT). Below: what happened.

## Trial of the check (26 Dec, `trial355.log`, first part in `trial355_first.log`)

120 made-up people on the real scans' own grid, taken to 1 mm and to 2 mm by adni_bank.py's own functions. The 2 mm scans are rebuilt from the 1 mm ones within .0007 at the spots, so the drawing equals the procedure there. Every refusal works
(another person's scaling, a place moved by 1 mm).
- **One repair before any real scan was read.** The second program first differed by .00101 in one of ten reads (limit .001). It read its rebuilt scans unrounded, while a bank stores 16-bit numbers. It now reads the scans as a bank stores them, and
  all ten reads agree to 5 decimals. The unrounded rebuild is still compared voxel by voxel (limit .01). The limits did not change.

## The check on the real scans

- Submitted 20:15 GMT, one CPU job, `burden-s355-check` (`job_s355.sh`).
- **26 Dec, 20:16 GMT: it stopped before anything was read.** Places done: 379 of the 1,121 training people have a lesion of 134 to 536 voxels, so those give the full amounts: T1 -.313 (middle half .189 to .481), FLAIR +1.041 (.876 to 1.252).
  At 95% only 18 places fit; at 90% all 32 (7th order). The next step refused: "SCALING t1: ... the 2 mm scans rebuilt within 0.0017 at the spots (the worst voxel) ...; voxels that are brain in one only: 843 in all".
- **The limit it broke was my own and is not in the rules:** at most 100 voxels per scan type that are brain in only one of the two banks. The rules' limit (rebuilt within .01 at the spots) passed at .0017.
- **Why** (`why355.py`, job `burden-s355-why`, counts only): my test counted a single 0 surrounded by brain as brain. That is right at 1 mm (a value rounded to 0) but not at 2 mm, where nearly all of them are real holes of the brain mask.
  None lies at a spot, and no brain voxel is rebuilt worse than .0034.
- **The fix, 20:20 GMT:** at 2 mm, brain = not 0, in that test only. The limit of 100, the drawing, the lesion contrasts and the places are unchanged. **No read existed yet, on real scans.** On the made-up scans the corrected file writes
  the same scalings to the last bit. The coordinator agreed (20:21 GMT), also to keeping each scan's scaling from before the spots (point 1 above).
- **Submitted again 20:23 GMT** as `burden-s355-check2` (`submit2_s355.sh`); the first round's code and refusal are kept on the cluster as `first_*`.
- **The scalings, 20:24 GMT:** a 1.02 to 1.07, b +.007 to +.018; 2 mm scans rebuilt within .0017 at the spots; brain in one bank only 18 (T1) and 14 (FLAIR) voxels, limit 100.
- **Against the exact procedure:** scaling the scans again with 32 spots in would shift a whole scan by at most .0020 (T1) and .0070 (FLAIR) and stretch it by at most .20% and .75%.
- **The labelled reader, 20:42 GMT (431 people, own part of the amount; the most any reader could get is .94):**

| spots | mL | T1 | FLAIR | goes on |
|---|---|---|---|---|
| 0 | 0 | .003 [-.022, .013] | -.003 [-.031, .014] | gate <= .05: passes |
| 4 | 1.1 | .82 [.77, .86] | .92 [.89, .94] | yes |
| 8 | 2.1 | .87 [.84, .90] | .93 [.91, .95] | yes |
| 16 | 4.3 | .90 [.87, .92] | .93 [.91, .95] | yes |
| 32 | 8.6 | .90 [.87, .92] | .93 [.92, .95] | yes |

## Trial of the pilot's code (`mock355.log`; made-up scans, processor only)

- Training half, passed: a contrastive run killed after a save and continued, the autoencoder in all three set-ups, step 0 equal to the trainer's own network, and every refusal.
- Scoring half: the first round ended "MOCK 355 FAILS" on **one check of mine**: the made-up autoencoder codes read .95 where I meant them to read low, so the rule rightly found no gap of .10 and never had to pick. I made those codes weaker
  (`world355.py`, 1 to .35) and ran the scoring half again (`REST=1`). No code of the pilot changed.
- `test_auto355.log`: the watcher against a made-up cluster passes: order, two runs at once, no ninth run, nothing while a job of stage 350, 352 or 353 waits, a failed run, a lost login, a second start.
- Stage 353 chose set-up C (random batches, learning rate 3e-4) at 20:41 GMT; the pilot's autoencoder will use it.
- The second round of the scoring half passed at 21:18 GMT: with a made-up gap of .44 at 32 spots it picks 32, and with a contrastive read under .30 the pilot ends. `mock355.log` holds both rounds.

## The second program and the verdict of the check (26 Dec, 21:43 GMT)

- **It agrees on all ten reads** (distance .00000 to five decimals, limit .001); voxels in the cubes differ by at most .0026 (limit .01). File: `out/logs/recount3.log`.
- **It ran in a job of its own.** Inside `burden-s355-check2` it had printed nothing after 40 minutes. The same unchanged program with 4 threads (`burden-s355-recount2`) hung in the same place, the matrix step of the fits; with 1 thread
  (`burden-s355-recount3`, `job_recount355b.sh`) it finished in 9 minutes. That step alone is fast at any thread count in the container, so the cause is probably two thread pools in one program getting in each other's way; I did not prove it.
  I tried to delete the two slow jobs, both mine; Run:ai answered "workload not found", so they may still be running. They write only to `recount.log` and `recount2.log`. So `stage355_check.log` never says CHECK DONE; its last checks were done by hand: no subject ID in any output, the recount agrees, nothing planted reads .003 and -.003.
- **Gates of part 1: all pass.** "Nothing outside the spots changes" holds by the way they are drawn, and the second program confirms the voxels in the cubes.
- **Go on: 4, 8, 16 and 32 spots.** Pilot: at most eight runs, 32 spots first. **Not submitted**; it waits for the answer to the report.
- Expected before: T1 .3 to .6 and FLAIR 1.0 to 1.6 (found .313 and 1.041); 32 places fit (yes, at 90%); 4 spots pass (yes).

## The pilot

- **Started 26 Dec, 21:44 GMT** by the watcher (`auto355.sh`, log `wait.log`, process number in `wait.pid`). Covered by the owner's choice of 26 Dec, 19:39 GMT; the coordinator gave the go at 21:44 GMT after the report. At most eight runs, two at a time.
  Autoencoder: stage 353's set-up C. Nothing of the main test starts.
- **32 spots read, 23:45 GMT.** R2 at step 20,000, T1 / FLAIR: contrastive -.09 / .31 (FLAIR rises from .11 at step 2,000, T1 never), autoencoder -.01 / -.03; labelled reader .90 / .93. Gates so far pass. The contrastive model is under .30 in T1,
  so by the rules the weaker strengths are not trained: one pair at 4 times the contrast, described only, then the end.
- **27 Dec, 00:06 GMT: contrastive at 4 times the contrast** reads T1 .78, FLAIR .86, but the untrained network already reads .12 / .69 there. The autoencoder's run was held back from 23:45 to 00:38 GMT (a job of stage 350, 352 or 353 waited).
- **Added after the first reads, described only (asked for by the coordinator, 00:38 GMT):** brain volume read from the same codes (`volume355.py`, `job_volume355.sh`), and the contrastive model's own matching task on held-out people, to tell lost spots from
  a badly trained network. Neither enters a rule.

## Result of the pilot (27 Dec 2026, 02:18 GMT; `out/pilot.txt`, `out/pilot.json`, `wait.log`; one seed)

R2 of the amount's own part, step 20,000, 431 people, 95% intervals over people. In brackets behind: the untrained network.

| 32 spots | model | T1 | FLAIR |
|---|---|---|---|
| real contrast | contrastive | -.09 [-.19, -.01] (.00) | .31 [.21, .39] (.00) |
| real contrast | autoencoder | -.01 [-.03, .00] (.00) | -.03 [-.09, .02] (.00) |
| 4 times | contrastive | .78 [.73, .82] (.12) | .86 [.83, .89] (.69) |
| 4 times | autoencoder | .14 [.05, .21] (.12) | .81 [.78, .84] (.69) |

- **By the rules the pilot ends without a pick:** the contrastive model reads under .30 in T1 at the largest strength. 16, 8 and 4 spots were not trained. Four of the eight allowed GPU runs were used. The main test does not start.
- **Gates: all pass.** Networks without spots at most -.005; untrained networks keep nothing at real contrast, and at 4 times T1 .12 is under .30; every training loss more than halves; the second program within 5e-14, no close call.
- **Gap of the lower reads:** -.06 [-.15, +.03] at real contrast, +.64 [+.58, +.72] at 4 times (described only).
- **The networks themselves are trained** (described only). Brain volume at step 20,000: T1 .98 to .99, FLAIR .93 to .94 in all four, as in the runs without spots (.987 / .937 and .993 / .932). Matching of held-out people: top-1 of .998 or better from step 2,000
  in both contrastive runs, loss .040 and .035 at the end (.041 without spots). So the spots are lost, not the training.
- **What it shows:** on whole 2 mm scans, 32 spots of 8 mm with the contrast of real lesions of that size are not kept by either model in T1, although a reader trained with labels gets .90. The contrastive model keeps part of it in FLAIR only.
  At 4 times the contrast the contrastive model learns it in T1 and the autoencoder does not; FLAIR says little there, because the untrained network already reads .69.
- **What it does not show:** one seed; a contrast no real lesion of this size has in the 4 times pair; 20,000 steps only (the contrastive FLAIR read was .26 at step 10,000 and .31 at the end, so longer training may add some); the amount is one number shared by all spots.
- Expected before: contrastive at least .30 in both scans at 32 spots, 35%. It did not happen.
