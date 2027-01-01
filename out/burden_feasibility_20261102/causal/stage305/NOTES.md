### Stage 305: E's network in every parcel, on ADNI (training; claimed 22 Dec 09:25, rules written 22 Dec 09:27, before this stage's code or any of its runs; desktop session db0ddce2; the user's words: "can we run the regional E models on adni?")

- **The question.** Stage 300 trained E's network (four stride-2 convolutions, flatten, one linear map) separately on
  each of 16 parcels of the synthetic scans and joined the codes. Does the same regional code, trained on ADNI, read
  more held-out anatomy than E's network on the whole brain at the same total width?
- **Not done before.** No stage has trained E's network per parcel on ADNI. Stage 166 planned 16 parcels with C's
  network and never ran. Stages 213, 218 and 238 trained one small encoder shared by 256 boxes. Stage 256 trained heads
  on frozen SimCLR features.
- **Known before these rules:** every result in HANDOFF and the stage notes by 22 Dec 09:25. Nothing of this stage.

#### The code (ER)

- **Parcels:** stage 156's GEO16, 16 geometric parcels of the brain (k-means on voxel positions; no label, no
  FreeSurfer; 16,348 to 19,844 voxels each). The file is `adni/stage156/work/parcels.npz`.
- **Training:** stage 288's command for the 32-unit whole-brain code (R_stop's recipe: the scan alone, code batches with
  31 neighbours, moves of up to 3 voxels and 3°, InfoNCE, AdamW at 1e-4, 20,000 steps, a checkpoint every 2,000), with
  **one change: every scan is zero outside the parcel.** The masked scan is what gets moved. Neighbours are read in the
  parcel's own code. The bank is R_stop's (`bank_n4_96`, 1,121 training people). Seeds 42, 1, 2: 48 runs.
- **Stopping point** of each run: stage 267's rule, unchanged. The checkpoint with the lowest held-out loss on the 275
  validation people, the earlier on a tie. No label and no test person.
- **ER:** per seed, the 16 codes at their stopping points side by side, 16 × 32 = **512 units, R_stop's width.**
- Why 32 units and not stage 300's 8: 8 was set for seven synthetic factors, and at 512 units in all the comparison with
  R_stop is not a comparison of widths.

#### The measure

- **Anatomy M,** as stages 267, 272 and 288 read it: 253 FreeSurfer measures of 982 people, read from each scan's code
  with five folds; the mean held-out R² (272 people no encoder trained on) over the measures the image reads; the
  seeds' median. Two tables: **whole** (each measure) and **own** (each measure minus what the table's top five
  components explain, so what is particular to it).
- **The reader:** stage 281's (ridge, then a kernel on what is left, wide grids) with one addition for joined codes: the
  kernel may also be a mean of one kernel per block of 32 units. Stage 300 showed that a single kernel over a joined
  code can miss a curved block. R_stop gets the same choices, its units cut into 16 blocks in their order.

#### The rule (stage 267's rule A, margins from stage 187)

- Δ = M(ER) − M(R_stop), held out, with a 95% interval from 1,000 resamples of people. Per table: **gains** Δ ≥ .03 and
  the interval above 0; **costs** Δ ≤ −.03 and the interval below 0; **level** |Δ| ≤ .01 and the interval inside ±.03;
  **unresolved** otherwise.
- **Reading:** "the regional code reads more" if a table gains and none costs; "reads less" if a table costs and none
  gains; "mixed" if one gains and the other costs; "as much" if both are level; otherwise "no clear difference".
- Noise: at these numbers stage 288's paired intervals were ±.005 to ±.012 wide, so .03 is well clear of it. No new
  simulation.

#### Gates (if R or T fails, nothing is read)

- **R:** with stage 187's own reader, R_stop's M is .280704 whole / .232381 own and ae512's .240432 / .184586 (stages 272
  and 251); with stage 281's wide reader both codes' M equal that stage's. Each within .002.
- **T:** a seed counts if all 16 runs finished with all 11 evaluations, and every export holds R_stop's people in R_stop's
  order at the step its curve names. At least two seeds; with two, the reading says so.
- **M:** every run checks its masked scans against the bank before training (equal inside the parcel, zero outside).
- A run whose training loss at step 20,000 is more than half its step-50 value is named; its block stays in the code.

#### Plain explanations, named before the results

- **Sixteen networks, not parcels.** Joining networks helps by itself: three whole-brain seeds joined read about .03
  more (stage 240). If ER reads more, this stage cannot say the parcels did it. The control is the same 48 runs without
  masks; it would be its own stage. Described here: three R_stop seeds joined (1,536 units).
- **Parcels are coarse and cut structures.** Stage 212's folds always chose its smallest boxes (256) for the medial
  temporal lobe and deep grey. Sixteen parcels are far larger. ER may read those no better than R_stop.
- **T1 and FLAIR are not aligned in this bank,** so a parcel holds slightly different tissue in the two scans. Stage 227
  found this changes nothing for much smaller boxes. Kept, so that the mask is the only change.
- **The reader.** Both codes are read by the same one; the readings without the block kernels are printed beside.

#### Described (no rule)

- M of ae512, of three R_stop seeds joined, of ER at step 20,000, of ER's untrained networks (the floor), and of stage
  256's box code (its top 512 components), all with the same reader.
- M over the medial temporal, deep grey and ventricle measures alone.
- Memorisation (stage 188's drop) and seed agreement of ER, as stage 288 read R_stop's (.180 and .969).
- Each parcel's stopping points, held-out loss and effective rank.

#### Expectation (before results, low confidence)

- Own table: gains, about +.03 to +.05. R_stop's 512 units use only 30 to 37 dimensions; 16 codes trained apart should
  hold more local detail. Whole table: level or a small gain.
- Memorisation no lower than R_stop's: each parcel's network is as large as the whole brain's and sees less.
- Medial temporal and deep grey: at most a small gain (coarse parcels).

#### Built and tested (22 Dec, 09:27–09:44, on the PC with made-up scans and codes; no rule changed)

- One number in the rules was corrected before any code: the table has 253 measures, not 254 (stage 281's score).
- `region305.py` runs stage 301's trainer copy (stage 267's with exact resume) unchanged and replaces only the class it
  reads scans through. The replacement returns the same scans, zero outside the parcel, from a copy of the parcel's box
  kept on the GPU. No masked banks are written (they would take about 88 GB). Loading was the slow part on the PC: 1.8 s
  a step from disk, .004 s from the GPU.
- **Same as a bank masked on disk** (`check305.sh`, deterministic algorithms, 30 steps): weights, evaluations and exports
  are identical. A run killed after step 20 and continued from its save at step 14 ends in the same weights.
  - The first version of this check passed without testing the resume: it killed the wrapper script, and the trainer ran
    on. It now kills the trainer and requires one resume line.
- **The job** (`job_train.sh`, `mock305.sh`): four parcels side by side, all processes killed once each had a save, the
  same command started again: four runs continued, finished and exported.
- **The scorer** (`score305.py`, `test_score305.py`, 11 tests in three groups): a made-up world where only the regional
  code holds the local factors reads "reads more"; one where the whole-brain code holds them too does not. A missing
  parcel leaves two seeds and says so; a wrong step, other people or other reference numbers are refused. The tests found
  that the reader's counts had to be cleared between readers; the job would have stopped there.
- **Submission** (`submit305.sh`, `wait305.sh`, `mock_submit305.sh`): stand-ins for ssh, scp and runai catch 12
  submissions covering 48 different runs; the watcher scores after 48 done marks, holds back a file with a subject ID and
  stops on a failed job. The real dry run passes every check at 09:43. `geo16.npz` is stage 156's GEO16 (same CRC as the
  cluster's file).
- **Plan:** twelve V100 jobs (`burden-s305-s{seed}-{a,b,c,d}`: one seed, four parcels, 8 cores), then one CPU scoring job.
  About 4 to 6 hours a job, an estimate from the PC's GPU (.59 s a step with four side by side); no V100 timing yet.
- Not submitted at this point; submitted at 09:48 (below).

#### Submitted (22 Dec, 09:48; the user: "Submit the jobs")

- `submit305.sh` ran at 09:48:13–09:48:56: every check passed, six files copied, twelve jobs created. All twelve had a V100
  (32 GB, dgx1 nodes) within a minute. `wait305.sh` watches from memory on the PC (PID in `wait.pid`, log `wait.log`).
- At 09:54 all 48 runs passed gate M, no log held an error and no job had restarted. Steps 450–500, losses 1.7 to 4.1.
- **Step time on a V100: .56 to .58 s with four runs side by side**, so about 3.2 hours for 20,000 steps, plus the
  evaluations and exports; expected end about 13:15. (Stage 288 took .80 to .92 s a step with one run on a V100, so
  holding the scans on the GPU trains about six times as many runs per GPU hour.)
- The scoring job has not been timed on real codes.

#### Planned: seed agreement per parcel (22 Dec, 12:21, before any score of this stage; described, no rule, no training)

- **Where it comes from:** the user's "Add it there" in session a2ff1eda (12:17), reported here by that session at 12:19. The scorer
  reads agreement only on the joined code's top 20 components. In stage 300 that read hid what the parcels show: E's blocks
  agreed at .88 and C's at .98, the joined codes both at .96. Rule A, `score305.py`, `job_score.sh` and `wait305.sh` stay as
  they are; this is a separate script and job after "SCORING DONE".
- **Question:** do the three seeds learn the same code in each parcel?
- **Measure:** stage 236's split of stage 184's a (K′, five folds) on the 431 people no run trained on:
  - **a_new:** a seed's code predicts another seed's, same scan. **s:** another seed's, other scan. **w:** the same seed's,
    other scan. **a_new − s:** what the seeds share but only one scan shows. Medians over the six ordered seed pairs (three
    for w), the two scans averaged.
  - Each target is first turned to its top 20 principal components, units standardized and components fitted on the
    training people. On raw units that nearly repeat each other a reads too low (stage 300: .24 where the truth was .50).
  - Beside a: agreement by component and weighted by variance, because a counts a nearly empty component as much as the
    first. Validation and test people also apart, because the stopping point is chosen on the validation people.
- **Codes:** the 16 blocks of 32 units at their stopping points, and the same blocks untrained. Whole-brain references:
  R_stop (512 units), and one added here: **stage 288's 32-unit code**, the same network, width, seeds and stopping rule
  without the mask, so the fairest reference for a block. Also the joined regional code, to show what joining hides.
- **Check first:** stage 131's 20-unit code, read in raw units as stage 236 read it, must give stage 236's nine values
  (a_new, s and w on all, validation and test people) within .002. Otherwise nothing is read.
- **Plain explanations, named first:**
  1. Untrained blocks can agree too, since random maps of one image keep its strongest variation. Read trained against
     untrained.
  2. A parcel has less to encode than the whole brain, so its top 20 reach into smaller components. A lower a than the
     whole-brain code's is not by itself less stable; read it by component.
  3. Each readout is fitted on about 345 people, which lowers a somewhat for every code.
- **Limit:** ADNI has no per-parcel code from C's network, so this cannot say whether E is less stable than C there. It
  only places E's blocks against untrained networks and the whole-brain codes.
- **Expected** (the training logs to step 12,000 have been seen: held-out loss is highest in g05 and g03): blocks' a_new .75 to
  .90 at the median parcel, above untrained in at least 14 of 16, below the 32-unit whole-brain code in most; .95 or more
  when weighted by variance; s below a_new by .05 to .20; g03 and g05 among the lowest.

**The seed check is built and tested (22 Dec, 12:28, made-up codes only; still no score of this stage).** Files: `agree305.py`
280a4b67e333, `job_agree.sh`, `submit_agree305.sh`, `wait_agree305.sh`, `test_agree305.py`, `mock_agree305.sh`, `checks_agree.txt`.
- In raw units it equals stage 236's measure number for number.
- **It reads a little low at ADNI's counts.** On made-up codes whose true a_new, s and w are .70, .50 and .70, 431 people read .67, .45
  and .66; 1,200 people read .69, .48 and .69. The unshared part scores just below 0 when a readout has 345 people to fit on.
  So compare codes with each other rather than with 1. The 156 test people read about .02 below the validation people for the
  same reason; the untrained blocks, where nothing was chosen on validation, show that gap on ADNI.
- With half the components shared and the rest holding .1% of the variance, a reads .47 and the variance-weighted agreement 1.00.
- The waiter, job and table run whole in a mock checkout; the dry run against the cluster passes.
- **Armed at 12:30** on the user's "Submit the check" in this session: two files copied to the cluster's `stage305/`, whose other
  files are unchanged. `wait_agree305.sh` (PC, PID in `wait_agree.pid`, log `wait_agree.log`) submits `burden-s305-agree` (one CPU
  job, 8 cores) after "SCORING DONE" and writes `agree.txt`. No stage 305 score existed then.

#### Training done; the first scoring job stopped on a wrong file layout (22 Dec, written 13:15, before any score)

- **Training:** all 48 runs finished between 13:00 and 13:05. No job restarted and no log holds an error.
- **The scoring job** (`burden-s305-score`) ran for 4 seconds from 13:09:46 and stopped in its join. `score305.py` asked stage 256's
  box code for `train_T1` and `train_FLAIR`; the file calls them `train_t1` and `train_flair`. The made-up file in my test had
  the same wrong names, so the test could not see it. By then the join had written all three seeds' codes, so gate T passes for
  the three seeds. **Nothing was scored or read.** The seed check's waiter stopped with it, as designed.
- **The fix:** those two names, in one line of `score305.py` (36e10d6ab10f is now 2eef42049537). The box code is described only; no
  rule, margin, reader or table changes. The test now has stage 256's own writer make that file. The other files the join and
  score read were compared with the cluster's: array names, the call (stage 288's tables, bank and functions) and the measure names.
- **The restart:** `resubmit305.sh` copies the corrected files over this stage's own and starts both waiters again
  (`S305_TRY=2`): the scoring job as `burden-s305-score2` with its own log, then the seed check. `mock_resubmit305.sh` ran both whole.
- **Restarted at 13:16** (`burden-s305-score2`, within the user's "Submit the jobs", which covered this scoring job). By 13:17 the join
  had passed: 16 of 16 parcels for each seed, 1,121 training people in R_stop's order.

#### The cluster keeps restarting the scoring job; finished pieces are now saved (22 Dec, written 14:08, before any score)

- **What happened:** `burden-s305-score2` has started four times: 13:16:55, 13:37:32, 13:54:58 and 13:58:23, each on a new pod. No log
  holds an error. The cause is not known: Run:ai answers "workload not found" for the job, and its event log cannot be read from
  here. Moves by the scheduler are the likeliest, as for earlier stages' jobs. Each start began the scoring again from nothing. A
  whole scoring needs about 30 minutes; the first three starts lasted at most 21, 17 and 3.
- **The change:** `resume_score305.py` (7b0fb05d71ee) runs `score305.py`'s own scoring step and saves each code's reads, the
  memorisation and the agreement as they finish (`adni/stage305/parts/`, on the cluster: R2 per measure and resample, nothing per
  person). A saved piece is used again only if its code, people, labels, reader and scorer are the same. `job_score.sh` (now
  3e2bc2f9a0ce) calls it and keeps a finished join. `score305.py`, the rules, the readers and the numbers do not change.
- **Tests** (`test_resume305.py`, `mock_score305.sh`; made-up codes): stopped four times, or with `job_score.sh` itself killed twice,
  the report equals `score305.py`'s own exactly, and each code is read once; a changed code, and only that one, is read again.
- **In place on the cluster at 14:07.** The fourth start runs on its own copy of the old script (`job_score_first.sh` keeps that file
  alive); a fifth start would use the new one. No job was submitted. Stage 301's note says a sixth stop ends a job for good.

#### Results (22 Dec, read 14:31, written 14:34)

Training 09:48–13:05 (48 runs, no restart). Scored by the fourth start of `burden-s305-score2` (13:58–14:27), which was not stopped,
so `resume_score305.py` was not needed. `burden-s305-agree` ran 14:27–14:29, one start. Reports: `rules.txt`, `agree.txt`,
`score.json`, `agree.json`. Gates R, T (three seeds) and M (48 of 48 runs) pass; every training loss halved.

**Verdict: the regional code reads more.** Both tables gain.

| held-out M | whole table (192) | own table (37) | medial temporal, whole (11) | deep grey, whole (7) | ventricles, whole (6) |
|---|---|---|---|---|---|
| **regional code, ER** | .329 | .283 | .297 | .318 | .715 |
| R_stop (whole brain, 512 units) | .285 | .233 | .290 | .253 | .702 |
| three R_stop seeds joined, 1,536 units | .286 | .235 | .288 | .245 | .702 |
| ae512 | .247 | .189 | .213 | .208 | .623 |
| stage 256's box code, its top 512 components | .336 | .287 | .319 | .300 | .646 |
| regional code, untrained | .142 | .087 | .125 | .147 | .464 |
| **ER − R_stop** | **+.044 [+.027, +.060]** | **+.050 [+.034, +.066]** | +.007 [−.016, +.031] | +.065 [+.036, +.093] | +.014 [−.001, +.029] |
| ER − box code | −.007 [−.033, +.012] | −.004 [−.022, +.012] | −.022 [−.058, +.008] | +.018 [−.024, +.062] | +.069 [+.030, +.104] |

- **Not an artefact of the reader or the stop.** Without the block kernels the differences are the same (+.044, +.050; block kernels
  were chosen in 5 to 8% of ER's fits). At step 20,000 ER reads the same (−.001 on both tables). Each regional seed is above each
  R_stop seed (whole .328 to .330 against .276 to .289; own .281 to .287 against .223 to .238).
- **Own parts by group:** ventricles +.054 [+.022, +.077] (6), deep grey +.034 [+.001, +.081] (2). No medial temporal own part is
  readable in this table.
- **Where the gain is** (post hoc; 227 measures that ER, R_stop or ae512 reads at .10 or more, not the rule's 192): cortical area
  +.057 (higher in 64 of 68), cortical volume +.045 (59 of 65), cortical thickness +.034 (41 of 48), subcortical and other volumes
  +.036 (33 of 46). Own parts of cortical area: .167 against .079, higher in 41 of 41.
- **Memorisation:** own-part drop .108, .105, .142 against R_stop's .180, .235, .113. **Seed agreement** (top 20 components): .974
  against .969. Both reproduce stage 272 for R_stop. **Directions in use** (participation ratio): 73 to 78 against 36 to 45.
- **Stopping points:** 15 of 48 runs were at their lowest held-out loss at the last step, 20,000 (median stop 18,000), so some might
  still improve. Held-out loss is highest in g03 and g05 (.56 to .68; the others .09 to .34).

**Against the expectation:** right on the own table (+.03 to +.05) and on the medial temporal lobe. Wrong on the whole table (expected
level or a small gain), on deep grey (expected a small gain at most) and on memorisation (expected no lower; it is lower).

**Plain explanations, after the results**

- *Sixteen networks, not parcels:* less likely, not excluded. Joining three R_stop seeds adds .001 to .002 here, not the .03 of
  stage 240's 20-unit codes. But those are three large networks, not sixteen small ones, and in simulation joining ten narrow
  whole-brain networks did win back most of what one had lost (stage 308's notes). The control is sixteen 32-unit whole-brain networks.
- *Parcels, not learning:* **not tested, and it should have been listed before the results.** Each parcel's own 32 principal
  components are the study's usual bar for regional codes (stages 213 to 218). ER beats its untrained self by .19, which says that
  training matters, not that it beats a PCA.
- *Coarse parcels:* fits the medial temporal lobe (no gain), not deep grey (+.065).
- *Unaligned T1 and FLAIR:* cannot make a gain.

**The seed check** (described, no rule; `agree.txt`). It reproduces stage 236's nine values exactly. On the 431 people not trained on,
top 20 components, medians over the seed pairs:

| | another seed, same scan | another seed, other scan | same seed, other scan |
|---|---|---|---|
| the 16 blocks, median (range) | .833 (.812 g01 to .906 g02) | .566 | .600 |
| the 16 blocks untrained | .103 | .028 | .119 |
| whole brain, 32 units (stage 288) | .913 | .747 | .767 |
| the 16 blocks joined, 512 units | .942 | .786 | .796 |
| whole brain, 512 units (R_stop) | .947 | .763 | .779 |

- Each parcel's seeds learn mostly the same code, but agree less than the whole-brain network of the same width, in 16 of 16 parcels.
  Joined, the regional code agrees across seeds as R_stop does.
- The leading components agree best (.96 for the first, .75 for the twentieth); weighted by variance the median is .870.
- Of what two seeds share in a parcel, .27 belongs to one scan only (.17 for the whole brain at 32 units).
- Expectation: right on .75 to .90, on 16 of 16 above untrained and on below the 32-unit whole-brain code. Wrong on .95 weighted by
  variance (.870), on the other scan being .05 to .20 lower (.27) and on g03 and g05 being among the lowest (.825, .833).

**What this does not show:** that the regions themselves make the gain (the two explanations above), or that E is less stable than C in a
parcel on ADNI (no such C codes exist).

**Next (set up as stage 317 on 22 Dec, with the user's yes):** one CPU job on saved codes and scans, rules first, with the same reader: (a) whole-brain networks joined (stage 288's
six narrower widths and R_stop, seven networks a seed, 21 in all); (b) each parcel's own 32 principal components, 512 units. If
neither comes near .329 and .283, the gain needs both the regions and the training. If (a) does, the clean control is needed (sixteen
32-unit whole-brain networks, GPU).

#### Figure (22 Dec 14:59; the user: "can you also create a simple png visualization of the result but in more detail with the R2 of the regional readouts")

`plot305.py` reads `score.json` and draws `regional_r2.png`: the five codes with their 95% intervals in both tables, then the regional
and the whole-brain code's held-out R² for each brain region (left and right averaged), for volumes, cortical area and thickness.
`regional_r2.csv` holds all 253 measures. It never re-scores. Each region's code read alone is in stage 317.
