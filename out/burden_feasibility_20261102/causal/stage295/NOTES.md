# Stage 295: as a feature grows, when is it learned, and which part does the matched width drop?

Rules written 21 Dec 2026, 14:42–14:44 (desktop session ba02715e), before any bank of this stage was built and before
any training. Claimed 14:37. The user, on the paper: "i want this paper to be as general as possible instead of
trying to find a really specific failure mode", then "Write the rules" (answering "Shall I write the rules for the
feature-strength sweep as the next stage?"). Building, copying to CREATE and training each need the user's OK.
The user then asked "can we run this stage on runai?" and gave the OK at 15:47: "Build and submit" (answering
"Build the three banks and submit stage 295's 60 runs to Run:ai's A100s?"). See "Built and submitted" below.

**Verdict (first read 22 Dec 14:24; read again with the rule's one extra dose 23 Dec 03:37, recorded 03:46): R4 is "not
decided", and no dose follows.** All gates pass. Of ten codes, those that hold sulcal's own part:

| units | × 0.05 | × 0.1 | × 0.2 | × 0.4 | × 0.63 | × 1 (main bank) |
|---|---|---|---|---|---|---|
| 8 | 0 | 0 | 0 | 0 | 1 | 10 |
| 10 | 0 | 0 | 0 | 0 | **5** | (15 of 15) |

At 10 units R1's words are "not learned" up to × 0.4, "learned in some seeds" at × 0.63 and "learned" at × 1: in order. No new
dose reaches the 8 of 10 that R2 and R3 need, so neither is read. See "The second read". Every run at × 0.63 was stopped and
continued from a save on Run:ai. **That changed nothing** (checked 23 Dec, 10:25): four unbroken copies trained on CREATE are
the same models byte for byte ("The restarts").

## Why

- Stage 278: across 70 incomplete codes, the part lost is only ever burden's, sulcal's or the ventricle's.
- Stage 279 lowered sulcal to burden's image effect (bank S1, sulcal × 0.05). The recipe then read sulcal's own part
  in 0 of 20 codes, at 8 and at 10 units, and burden's in 20 of 20. So S1 showed a second way to lose a feature
  (never learned, at any width), but it could not test the main bank's way (lost in some seeds at 8 units, kept at
  10). Its notes say so: "No dose between × 0.05 and × 1 was trained."
- This stage trains the doses between. It asks two things:
  1. **Strength.** With spare room (10 units), at what dose does sulcal's own part come in?
  2. **Room.** At doses where 10-unit codes are complete, is the 8-unit code incomplete in some seeds, as on the
     main bank, and is the part it drops the weaker one, whichever that is?
- The general rule under test: **a code with room for one part too few drops the weakest part it could otherwise
  learn; a part below what the recipe learns is absent at any width.** Burden on the main bank would be one case.

## Terms

- **Own part:** a factor's own noise in the generator's graph, the part its parents do not predict.
- **Dose:** the factor by which the renderer's sulcal amplitude is multiplied (`build279.py --amp sulcal=DOSE`).
  The main bank is × 1; stage 279's S1 is × 0.05. Nothing else changes: the same subjects, latents and draws.
- **Complete:** stage 96's kernel rule, unchanged (the own parts' weakest direction and the ventricle–burden pair's
  weakest direction each read at .40 or more in both views, on the bank's 1,000 test subjects).
- **Held:** one own part's kernel R² (stage 278's `tally.py`, kept per part) is .40 or more in both views. A complete
  code holds every part.
- **Lost direction and shares:** as stage 278. The weakest direction among the seven own parts and the share of it
  on each part (mean of the two views). s is sulcal's share, b is burden's.
- **Cell:** one dose at one width: ten codes, seeds 6–15.

## Known before these rules

- **The two ends, under this stage's definitions** (read 21 Dec 14:40 from `stage279/scores.json` and
  `stage278/tally.json`; no new readout).

  | dose | units | sulcal held | burden held | complete | source |
  |---|---|---|---|---|---|
  | × 0.05 | 8 | 0 of 10 (reads −.13 to −.07) | 10 of 10 | 0 of 10 | stage 279, S1 |
  | × 0.05 | 10 | 0 of 10 (−.12 to −.09) | 10 of 10 | 0 of 10 | stage 279, S1 |
  | × 1 | 8 | 10 of 10 (lowest .52) | 7 of 10 | 6 of 10 | stage 76 B = stage 279's M, seeds 6–15 |
  | × 1 | 10 | 15 of 15 (lowest .74) | 15 of 15 | 15 of 15 | stages 85 and 97, seeds 36–40 and 66–75 |

  At × 1 the four incomplete 8-unit codes' lost direction is burden .55, ventricle .19, sulcal .16.
- **Sizing** (stage 279's `size/`, 60 subjects). Sulcal's image effect in T1 grows about in proportion to the dose:
  0.71 at × 0.04, 0.91 at × 0.05, 3.11 at × 0.18, 4.46 at × 0.25, 26.5 at × 1 (burden's is 0.89). A supervised linear
  reader of the scans finds sulcal's own part at .56 / .77 at × 0.05 and .78 / .85 at × 1.
- **Stage 279's lesson:** image effect and the supervised read did not say what the recipe learns. So the doses here
  are a fixed grid between the two ends, with one more dose placed by a rule below, not sized by image effect.
- **Stage 283** (a second local spot at two doses) finished training at 14:13 and was being scored while these
  rules were written. I have not seen any of its readings.

## The banks

| bank | dose | sulcal's image effect in T1, by the sizing |
|---|---|---|
| A10 | × 0.1 | about 1.8 (twice burden's) |
| A20 | × 0.2 | about 3.5 |
| A40 | × 0.4 | about 7 |

- Each step doubles the dose from S1's × 0.05; the last step to the main bank is × 2.5.
- Folders `bank_causal_nofield_fixedpos_s295a{10,20,40}`, built by stage 279's `build279.py` unchanged, residual
  channel by `residual_bank.py BANK t1_04 flair`. About 6.8 GB each.

## Gates on each bank, before any training

- **B0.** `build279.py` is the committed file (no change since stage 279), and stage 279's `test_build279.py` passes
  again: with no change the builder reproduces the main bank's first subjects exactly.
- **B1.** No subject's latents differ from the main bank's, in any split.
- **B2.** By `effect.py` on 120 test subjects: burden's image effect is within 5% of the main bank's 0.89, and
  sulcal's lies between S1's (0.83) and the main bank's (26.5) and rises with the dose.
- **B3.** `readable.py` reads sulcal's own part from the scans at .52 or more in the lower view.
- A bank that fails a gate is dropped and the notes say so. The other banks stand.

## Runs (only after the user's OK)

- The frozen recipe (tracked `warm.py`, sha256 69506dc92387…) with stage 76 B's flags, changed only in the bank and
  in `--content-units`: **8 and 10**. Seeds 6–15, 20,000 steps, evaluations every 2,000.
- Three banks are 60 runs: six A100 jobs of ten trainers on CREATE (stage 279's `job.sbatch`, about 3 h 20 min
  each). The refinement below adds at most 20 runs. (Amended 21 Dec, before any run: Run:ai's A100 nodes, twelve
  jobs of five trainers; see "Built and submitted".)
- **G1.** Every run's log ends with DONE at step 20,000 on an A100. A run that does not is named, never scored.
- **G2.** In the same scoring call, S1's twenty codes and the main bank's ten 8-unit codes are read again and give
  the table above. If not, nothing is read.

## Rules

- **R1, strength (each cell).** From the number of codes that hold sulcal's own part:
  - 0–2 of 10: **not learned.** 3–7: **learned in some seeds.** 8–10: **learned.**
  - Over the five doses (the two ends included), the words at 10 units must not step down as the dose rises. If
    they do: **not in order**, and the stage is reported cell by cell with no general reading.
- **A dose qualifies** for R2 and R3 when its 10-unit cell reads "learned" and at least 8 of its ten 10-unit codes
  are complete. (The main bank qualifies by the table above.)
- **R2, room (the new doses that qualify, pooled).** Complete codes at 10 units against 8 units, Fisher's exact
  test, one side.
  - p below .05: **the 8-unit code is complete less often; spare units restore it,** as on the main bank.
  - Otherwise, with two or three doses pooled: **no width effect shown.** With one dose: **not decided** (see
    Chance).
- **R3, which part (each qualifying new dose with at least two incomplete 8-unit codes).** Over those incomplete
  codes, stage 279's words:
  - s is .50 or more: **the loss moved to sulcal.** s from .25 to .50: **the loss is shared.**
  - s below .25 and b at .50 or more: **the loss stayed with burden.** Otherwise: **mixed.**
- **R4, the stage's reading,** from R2 and from R3 at the lowest qualifying new dose.
  - R2 passes and R3 reads "moved" or "shared": **the matched-width loss is not burden's alone: with room for one
    part too few, the code drops the weaker part.** ("Shared" is the weaker form and is named as such.)
  - R2 passes and R3 reads "stayed with burden" (after the extra dose, if the rule below calls for one): **the loss
    stays with burden, however weak sulcal is.** The general rule fails for sulcal.
  - R2 reads "no width effect shown": **the main bank's failure did not appear at these doses**; reported as it is.
  - No new dose qualifies, or R2 is "not decided", or R3 reads "mixed" or cannot be read: **not decided**, with
    every cell given.

## One more dose, placed by rule (fixed now, at most once)

- **If no new dose qualifies:** one bank at the geometric mean of the highest new dose that does not qualify and
  × 1 (after A40: × 0.63).
- **If a new dose qualifies, but at the lowest one R3 reads "stayed with burden" or cannot be read, and the dose
  below it does not qualify:** one bank at the geometric mean of those two doses (for example × 0.14 between A10
  and A20).
- Otherwise none. The new bank passes the same gates and trains the same twenty runs. The rules are then read
  again over all doses. Nothing else is added after results.

## Described, no verdict

- Per cell: how many codes hold sulcal's own part, how many hold burden's, how many are complete; each part's
  median read; s and b.
- The supervised reader's value for sulcal at each dose (gate B3), beside the codes' reads: at low doses the scans
  themselves hold less of it.
- "Held" at bars of .30 and .50 beside .40.
- When sulcal comes in: the trainer's own reading of sulcal at each of a run's ten evaluations.
- **Burden against sulcal at 8 units** (a lead from stage 279, where burden read .69 with sulcal out against .55):
  at each dose, burden's read in the codes that hold sulcal beside those that do not.

## Chance, computed before the rules were fixed (`chance295.py`, `chance.txt`; exact sums, ten codes per cell)

- **R1.** A part held at a true rate of .05 or less reads "not learned" in 98.8% of cells or more; at .95 or more
  it reads "learned" in 98.8%. At .10 or .90 the middle word comes up wrongly in 7%. So "learned in some seeds"
  means a rate clearly between .1 and .9, and a cell with 2 or 8 held sits near a line.
- **R2.** With no width effect it passes in at most 2.6% of cases. With the main bank's effect (.6 complete at 8
  units, .95 at 10) it passes in 43% with one dose, 81% with two and 94% with three. That is why one dose alone
  reads "not decided" and not "no width effect". The smallest gaps one dose can show are 4 → 9 and 6 → 10; the main
  bank's own 6 of 10 against 15 of 15 gives p = .017.
- **R3.** Two incomplete 8-unit codes are there in 95% of cases at a complete rate of .6, and 62% at .8. On the
  main bank sulcal's share is .44 or more in 2 of 16 incomplete codes and .15 on average (stage 278), so a mean of
  .50 for a part named in advance does not come from chance; "shared" is the weak reading.

## Plain explanations to keep in view

1. **Twenty thousand steps.** A part near the line may only be late: burden comes in at 6,000–18,000 steps. "Not
   learned" here means not by step 20,000.
2. **Less of it in the scans.** At low doses even a perfect code reads sulcal lower (the supervised reader: .56 in
   T1 at × 0.05), so the .40 bar is harder to reach. Gate B3 and the described bars are there for this.
3. **Burden changes too.** With sulcal weaker the lesion may be easier to find (burden read .70 at 10 units in S1
   against .65 on the main bank). So "the weaker part" is judged by the dose's order, not against a fixed burden.
4. **The residual channel** is recomputed per bank and may pick up a weak sulcal part differently at each dose.
5. **One recipe, one feature.** Sulcal is the only part that shrinks smoothly (stage 279's gates). E's network
   (stage 277) and the local spot (stage 283) are not in these rules.
6. **Ten seeds per cell,** the same seeds in every cell. Counts, not rates.

## Expectation (mine, before any result; low confidence throughout)

- R1: in order. × 0.1 not learned; × 0.2 even odds; × 0.4 learned. So one or two new doses qualify.
- R2: a width effect is there, but with one or two doses the rule reads it only about half the time.
- R3 at the lowest qualifying dose: "moved" or "shared" a little more likely than "stayed with burden". The recipe
  was tuned on a small spot, so near its line sulcal should be the fragile one.
- R4: "not burden's alone" about one in three; "not decided" about one in three; "stays with burden" one in five.
- The extra dose will probably be needed.

## What this stage does not cover

- A local feature (stage 283's spot), plain batches (the negatives' side of the picture), other networks, longer
  training. Each would be its own stage or an amendment written before this stage's results.

## Built and submitted (21 Dec, 15:48–16:38; no result of this stage exists yet)

### Two amendments, both before any run

- **Where it trains: Run:ai's A100 nodes, not CREATE** (the user's request). Twelve jobs of five trainers, one A100
  each (`--node-type A100`), in place of six CREATE jobs of ten. The trainer on Run:ai is the recipe's (sha256
  69506dc92387, checked), and the recipe is bit-identical between A100s on the two clusters (stage 279's arm M).
  Gate G1 already says "on an A100"; `job.sh` refuses any other GPU. No rule changed.
- **A10's jobs went out before A20 and A40 were measured** (16:07, to take a place in the queue). At that time A10
  passed B0, B1, B3 and B2 against both ends (S1 and the main bank). B2's order over all doses was read at 16:33,
  before any run had finished, and holds.

- **A third amendment, 21 Dec 22:38, before any run of this stage has been bundled or read: the same runs are
  queued on CREATE as well** (the user: "Queue on CREATE", answering "Queue stage 295's unfinished runs on CREATE as
  well?"). Run:ai's scheduler keeps stopping the A100 jobs (6 of 60 runs after six hours).
  - Six CREATE jobs, one per bank and width, ten seeds side by side on one A100 (`create/job.sbatch`, from stage
    279's). The command, the flags and the run names are those of `runai/job.sh`. The Run:ai jobs stay.
  - **Whichever cluster finishes a run first supplies it.** No rule changes, because the recipe is bit-identical
    between A100s on the two clusters (stage 279's arm M on CREATE equals stage 76 B on Run:ai byte for byte). So
    two copies of one run are one file.
  - **That is checked, not assumed:** for every run finished on both clusters the watcher compares `model.pt`'s
    checksum on both with the PC's copy. A run whose copies differ is not counted as back, so nothing is scored
    until the difference is explained.
  - Gate G1 is unchanged: every job start names an A100. CREATE's job logs carry the same START line and are read
    too; `create/job.sbatch` refuses any other GPU.
  - What differs and does not enter the computation: ten trainers on an 80 GB A100 (CREATE) against five on a
    40 GB A100 (Run:ai).
  - A run already finished on Run:ai is not trained on CREATE (`stage295/done_elsewhere.txt` there, kept current
    by the watcher). The reverse does not hold: a Run:ai job may still train a run that CREATE has finished. That
    costs GPU time only, and gives one more checksum pair.

- **A fourth amendment, 22 Dec 01:26, before any run of this stage has been bundled or read: a Run:ai job that is
  moved continues its runs from their last save** (the user: "Switch them", answering "Switch stage 295's Run:ai
  jobs to the resumable trainer?"). At 01:26: 16 of 60 runs finished, no bundle and no reading exist.
  - **What changes.** The cluster's `stage295/job.sh` is replaced (by a rename; the first version stays there as
    `job_v1.sh`). A job that Run:ai starts from then on trains each unfinished run with stage 301's copy of the
    trainer (`stage301/warm.py`, sha256 74919e5963e4) and `--resume-every 1000`, through stage 301's
    `run_resumable.sh`. The flags, the bank, the seed, the run names and the three CPU threads are unchanged.
    - A run with a saved state continues from it. A move then costs at most 1,000 steps.
    - A run without one (every run at its first start under the new script) has its unfinished folder and log
      moved to `stage295/aside/` and trains from step 0, as before, but now saving.
    - A finished run is left alone, as before.
  - **What does not change.** No job is deleted or submitted. Jobs running now keep their trainers until Run:ai
    moves them. CREATE's jobs are not touched. Rules R1 to R4, gates G1 and G2 and "whichever cluster finishes a run
    first supplies it" stand as written.
  - **Why this is the same run.** Stage 301's gates (PC, RTX 3090): for the recipe's command the copy gives the
    same files, byte for byte, as the cluster's trainer (69506dc92387), and a run stopped and continued gives the
    same files as the unbroken run. None of that was tested on an A100, so this stage checks it there:
    - **Gate G3, the copy on the A100.** For every run finished under the copy, each earlier unfinished log of that
      run by the cluster's trainer (kept in `stage295/aside/`) must agree with the finished log at every step both
      hold: the loss lines' values and the evaluation lines, as printed. The gate passes if no pair differs and at
      least one run is compared over 1,000 steps or more. It also passes if no run was finished under the copy.
      A copy-trained run that has no earlier log to compare is named.
    - **Resume on the A100.** The watcher already compares `model.pt` between the clusters for every run finished
      on both. A run continued from a save on Run:ai and finished unbroken on CREATE is that test. If such a pair
      differs, resume is not exact on the A100: every run that was continued from a save is then supplied by an
      unbroken copy (CREATE's, or trained again), never by the continued one. If no such pair exists when the stage
      is read, the reading says that resume was checked on the 3090 only.
  - **If the copy fails to start in the cluster's image** (it has never run there): a run whose trainer exits with
    an error before its first save is moved to `stage295/aside/` and trained from step 0 by the cluster's own
    trainer through `runai_warm.sh`, exactly as before the switch. So a fault in the copy cannot leave a job with
    nothing training.
  - **Not covered.** A run can lose the last lines of its log when a node dies. The continued log then has a gap in
    its step lines. Gate G3 compares the steps both logs hold, so a gap is not a difference.

### The banks' gates (`gates.txt`, `gates.json`; all three pass)

| bank | dose | B1: redrawn subjects | B2: burden's E against the main bank's | B2: sulcal's E (T1 / FLAIR) | times burden's | B3: sulcal read from the scans |
|---|---|---|---|---|---|---|
| A10 | × 0.1 | 0 | 1.009 | 1.64 / 6.12 | 1.8 | .65 / .79 |
| A20 | × 0.2 | 0 | 1.009 | 3.31 / 12.44 | 3.7 | .70 (lower view) |
| A40 | × 0.4 | 0 | 1.007 | 7.34 / 28.07 | 8.2 | .74 (lower view) |

- **B0 passes:** `build279.py` is the committed file (608bb24b5c58) and `test_build279.py` passes again.
- Sulcal's E lies between S1's 0.83 and the main bank's 26.5 and rises with the dose.
- Each bank took 12–13 minutes to build and 4 to measure on the PC (`gates295.sh`, `gates.log`).

### On Run:ai

- **Copies** (`runai/copy_banks.sh`, `copy.log`): each bank is on the cluster with all 25 files' checksums equal
  (`READY295.json`).
- **Jobs** (`submit295.sh`, `submit_a*.log`; `runai/job.sh` is the cluster's `stage295/job.sh`, 44fae4ed5762):
  `burden-s295-{a10,a20,a40}-{8,10}-{a,b}`, seeds 6–10 (a) and 11–15 (b). A10's four at 16:07, A20's at 16:26,
  A40's at 16:38.
- **State at 16:38.** The three working A100 nodes were full (8 of 8 GPUs each; the fourth node is down).
  - `burden-s295-a10-8-a` started at 16:09 on an A100 and trains (step 1,500 at 16:29, 0.74 s a step: about four
    hours a job, slower than the 3.5 I had assumed).
  - Run:ai's own reports are not to be trusted today. That running job is "workload not found" and absent from
    the list. A20's four jobs are listed "Failed" with the message "There are issues with your connection to the
    cluster", yet each has a pod waiting for a GPU. A10's 8-b and 10-b are also "not found" and have no log: they
    are waiting or lost, and only a START line in their job log will tell.
- **Watcher** (`wait295.sh`, PID in `wait.pid`, lines in `wait.log`): every 10 minutes it counts DONE logs and the
  jobs' START lines. More than twelve START lines means the scheduler stopped a job and started it again; its
  unfinished runs then begin at step 0 (finished ones are kept). When every run is DONE it copies the runs back,
  compares checksums, saves each job's events and starts `score295.sh`.
- **Scoring** is written before any result: `score295.py` (bundles, stage 278's `tally.py`, gates G1 and G2, rules
  R1–R4, the extra dose's rule), `test_score295.py` (13 tests of the rules pass), `score295.sh`.
- **Disk:** the three banks take 20.4 GB on the PC, which leaves 9.9 GB free (95% used, 16:37).
- **State at 19:16** (from the run logs on the cluster, not from Run:ai's list): all four A10 jobs train on A100s
  (started 16:48, 16:48, 17:11, 18:10). `burden-s295-a10-8-a` was stopped and started again once (16:09, then
  16:48, a new pod), so its five runs began again at step 0; its seed 6 then ran all 20,000 steps (first log line
  step 50, DONE 18:58). Five runs are DONE; trainers in one job run at 0.36 to 0.60 s a step. A20's and A40's
  eight jobs still wait for a GPU. No run of this stage has been bundled or read.
- **State at 22:14: the scheduler keeps stopping the jobs.** From the cluster's job logs (a new pod name on each
  START line):
  - `a10-10-a` finished (five runs DONE by 19:16).
  - `a10-8-a` has started four times (16:09, 16:48, 20:38, 21:40). Its seed 6 is DONE; seeds 7–10 had reached
    steps 14,800–17,250 at 19:16, were stopped, and are at about step 4,500 again.
  - `a10-10-b` started twice (17:11, 20:40); its runs had reached 13,000–17,000 and are at 10,000–14,200 again.
  - `a10-8-b` (18:10, 20:50) and `a20-10-a` (19:16, 20:50) were both stopped at 20:58, at steps 550–1,000 of their
    second start, and wait for a GPU.
  - Seven jobs have never started. **6 of 60 runs are DONE after six hours.** A stopped job loses every run that
    had not finished; finished runs are kept. No traceback.
  - This is what happened to stage 259 on Run:ai (stopped nine times in 15 hours, then moved to CREATE).
- **Watcher restarted 22:15** (my own process, stopped by its PID). It counted START lines, 11 at 22:10, as jobs
  that had started, so with twelve lines it could have given up while seven jobs had never run. It now counts
  the jobs whose log has a START line (5 of 12) and gives up only after 360 quiet minutes, not 90.
- **Known to this session before any read of this stage** (19:17): another session's interim look at stage 296's
  first five whole-brain codes (E's network holds the weak spot in 1 of 5 at 9 units; see stage 296's notes), and at about 22:10 its look at all ten (2 of 10; the recipe 1 of 10). The
  user asked at about 16:55 whether this stage uses "the best architecture we have found so far ? e.g. E". It does
  not (item 5 under "Plain explanations"). An E arm would be an amendment, written before this stage's first read.
- **Not done:** the kept-checkpoint reader for "when sulcal comes in" (described only; the trainer's log does not
  read sulcal, as in stage 296).

### On CREATE (21 Dec, 22:23–22:40; the third amendment above)

- **Login and room.** The lasting connection to CREATE was still open, so no new approval was needed. Scratch held
  170 GB of its 200 before the copies and 191 GB after: 9 GB are left there.
- **Checks** (`submit_create295.sh`, `submit_create.log`): CREATE's trainer is the recipe's (69506dc92387), its
  `runai_warm.sh` is the same file as Run:ai's, `reference/flags.txt` is the PC's; no run, log or job of this
  stage existed there.
- **Copies** (`create/copy_banks.sh`, `copy_create.log`), 22:26–22:38: each bank identical on both sides (25
  files), `READY295.json` written.
- **Jobs**, submitted 22:38: 39468070–39468075, `s295-{a10,a20,a40}-{8,10}`, 28 cores, one A100 80 GB, a 6-hour
  limit (stage 279's ten-trainer jobs each took 3 h 18–19 min). The script's dry mode on CREATE's login node lists
  54 runs to train (A10: 9 at 8 units, 5 at 10 units; the others ten each); the six finished on Run:ai are left out.
- **Queue.** 63 jobs waited in the partition at 22:23. Stage 279's and 283's seven jobs of this shape waited 7.2 to
  12.0 hours on 20–21 Dec. My estimate: the first start between 06:00 and 11:00 on 22 Dec, 3 h 20 min a job.
- **Watcher.** `wait295b.sh` replaced `wait295.sh` at 22:39 (the old one stopped by its PID; PID in `wait.pid`,
  lines still in `wait.log`). It reads both clusters, keeps CREATE's list of runs finished on Run:ai current,
  ends when every run is finished on one or the other, copies each run back once and compares checksums with
  every cluster that finished it, then starts `score295.sh`. It deletes and cancels nothing.
- **The six finished runs are on the PC** (the watcher's copy-only mode, 22:28): six checksums equal Run:ai's.
- **Not tested:** no short test job ran on CREATE. `create/job.sbatch` is stage 279's proven script but for the
  bank's name, the ready file, the START line, the A100 check and the list of runs to leave out.
- **Left for the end, by hand:** once every run is back, the Run:ai jobs still queued are redundant and should be
  deleted; a CREATE job that starts then ends at once by itself.
- **State at 22:39:** 6 of 60 runs DONE. Run:ai: 15 job starts, 6 of 12 jobs have started, 3 listed Running.
  CREATE: 6 pending.

### The resumable trainer, offered 22 Dec 01:10 (adopted 01:51: see the fourth amendment and "Switched" below)

Stage 301 (another session, at the user's request) made a copy of the trainer that saves its whole training state
every N steps, so a run that Run:ai moves continues from its last save instead of from step 0. The user had its
session tell this one that stage 295 can switch. Switching is a change of trainer, so it needs an amendment written
before this stage's first read, and the user's OK. Nothing in this section is an amendment; it records what was
checked before the user was asked.

- **Where the runs stand (01:18):** 16 of 60 finished. Run:ai started its 12 jobs 33 times between 16:09 and 00:50
  (`a20-10-a` six times, `a20-8-a` five times in the hour to 23:31). Since 23:31 no running job has been moved: the
  six running jobs have run unbroken for 30 to 110 minutes, at 0.35 to 0.86 s a step.
  - If nothing more is moved: Run:ai finishes the 8-unit runs on A20 by about 02:30 and both A40 cells by about
    05:30. CREATE finishes A10 and A20 at 8 units by about 04:30 and starts A20 at 10 units at about 05:30 (its
    estimate), so all 60 would be back by about 10:00.
  - CREATE's own estimate for its two A40 jobs is 26 Dec. If Run:ai moves the A40 jobs again, those 20 runs have
    no other near route.
- **Checked for a switch (read-only; nothing copied or changed on either cluster):**
  - The Run:ai checkout holds neither stage 301's folder nor stage 267's. Stage 301's `warm.py` imports 64 other
    files of this repository; all 64 have the same checksum in the Run:ai checkout as on the PC. So a switch needs
    three files copied (`warm.py`, `run_resumable.sh`, `resume301.py`), nothing else.
  - Every job start so far names one GPU type (A100-SXM4-40GB), so a saved state would not be refused for its GPU.
  - Stage 301's gates ran on the PC's RTX 3090 only. On an A100 the copy is untested. A switch here would bring its
    own check: a run started again under the copy must print the same loss lines as its earlier, unfinished log
    by the recipe's trainer, step for step, as far as that log goes.
- **How a switch would be made without losing a step:** replace the cluster's `stage295/job.sh` (by a rename, never
  an edit in place) with one that trains each unfinished run through `run_resumable.sh` and stage 301's trainer
  with `--resume-every 1000`. Running jobs keep their trainers. Only a job that Run:ai moves reads the new script.
  Its first start still trains from step 0 (the old trainer left no saved state); each later move costs at most
  1,000 steps. No job is deleted or submitted. CREATE's jobs are left alone: nothing moves a job there.
- **Not adopted tonight because** the jobs are not being moved now, a switch helps only a job that is moved twice
  more, and it changes the trainer of a running stage, which is the user's decision. Asked 22 Dec 01:22.

### Switched to job script 2 (22 Dec, 01:26–01:52; the user: "Switch them")

The fourth amendment was written at 01:26, before any of the code below. No bundle and no reading of this stage
existed then or exists now (`run/` is absent).

- **Built:** `runai/job_resume.sh` (job script 2, sha256 9d7e5ee16868), `switch295.sh`, `copy295.py` (gate G3),
  `test_copy295.py` (10 tests pass), gate G3 in `score295.py` (its 13 tests still pass), and one line in
  `score295.sh` that runs the copy check before any bundle is made.
- **Tested on the PC first** (`runai/test_job_resume.sh`; RTX 3090, 90-step runs, a save every 25 steps, in a
  stand-in tree laid out like the cluster checkout with the cluster's own trainer and `runai_warm.sh`):

  | part | what happened |
  |---|---|
  | B | the cluster's trainer, stopped after step 60: an unfinished run with no save, as the running jobs leave |
  | C | job script 2 moved that run aside; the copy trained from step 0; stopped after step 60, its save at step 50 |
  | D | job script 2 again: continued from step 50, DONE. `model.pt` equals the cluster's trainer's unbroken run byte for byte; the step lines are the same |
  | E | job script 2 once more: the finished run was left alone |
  | F | gate G3 on these logs passes (the lines up to step 60 are the same) |
  | G | the copy made to fail at its start: the run went aside, the cluster's trainer trained it from step 0; `model.pt` equals the copy's unbroken run byte for byte |
  | H | the copy's file changed by one byte: job script 2 trained the first version's way from the start |

  - Two faults of mine in the first test run, neither in the job script. Its wait in C fired on the earlier log, so
    the copy was stopped seconds after it started and D trained unbroken. And I edited the test script while it
    ran, so I stopped that run (my own process) and checked G and H by hand. The second run (`REUSE=1`) passed C
    to F with the wait corrected.
- **The switch, 01:51:23–01:51:35** (`switch.log`): stage 301's three files copied to the cluster's `stage301/`
  with checksums (`warm.py` 74919e5963e4, `run_resumable.sh` 66e1cef73170, `resume301.py` da1d4f253b04); the
  first job script given a second name, `stage295/job_v1.sh` (a hard link, so a shell that has it open in a running
  job reads on from the same file); job script 2 renamed over `stage295/job.sh`.
- **At the switch:** 22 of 60 runs finished. No job had started since 00:50 (33 starts in all), 33 run logs had
  been written in the three minutes before, and no job had run job script 2. So nothing changed for any running
  trainer. The two jobs still waiting for a GPU will start under job script 2.
- **First use on the A100, 01:54–02:03** (a first look, not the gate; `copycheck/early/copy_check.txt`):
  - Run:ai moved job `a40-10-b` at 01:54:27, three minutes after the switch. It started under job script 2 on an
    A100-SXM4-40GB. Its five unfinished runs (seeds 11–15 at 10 units, at about step 7,400 under the cluster's
    trainer) went to `stage295/aside/`, and the copy trained each from step 0. No way back was used: the copy
    starts in the cluster's image.
  - **The copy prints the same lines as the cluster's trainer on the A100.** At 02:03 each of the five runs was
    compared with its earlier log at every step both held: 18 to 26 lines per run, up to step 750 to 1,100 (loss
    lines, the step-0 evaluation, and the neighbourhood lines at steps 1, 501 and 1,001). No line differs.
  - Four of the five had written their first save at step 1,000 by 02:03 (16.7 MB each).
  - The file `resume301.py` on the cluster is the one stage 301's session corrected at 01:28 (da1d4f253b04; the
    cut drops NUL bytes and marks lost lines). My PC test used that same file.
- **Not yet seen:** a run continued from a save on an A100. `first_use295.sh continue` (a background task of this
  session, lines in `first_continue.log`) ends when a run is 100 steps past the save it continued from. The
  earlier logs of these five runs reach step 7,400, so if that job is moved again before then, the lines after
  the save can be compared with the cluster's trainer's unbroken lines.
- **To go back:** on the cluster, `mv stage295/job_v1.sh stage295/job.sh`.
- Recorded 01:53. First use recorded 02:04.
- **State at 12:06 on 22 Dec: 55 of 60 runs finished** (`wait.log`; no traceback). Session f6b2d08a reported the
  first two points at about 12:03; I checked each on the clusters myself, read-only.
  - **Job `a20-10-a` on Run:ai is dead for good** (× 0.2, 10 units, seeds 6–10). Its five logs stop at 23:30 on
    21 Dec at steps 1,850–2,300. Run:ai's message is "Job has reached the specified backoff limit": it had been
    started six times. It died before the switch, so it left no save. A stop by the scheduler counts towards
    that limit, and none of this stage's submit commands sets `--backoff-limit`.
  - **CREATE trains exactly those five runs:** job 39468073 (`s295-a20-10`) started at 11:53:48 and was at step
    2,200 at 12:06 (.35 s a step), so it should end at about 13:50. The frozen recipe gives the same run on
    either cluster's A100s. Nothing is resubmitted on Run:ai.
  - **The copy, all the way:** the five runs that job script 2 trained (× 0.4, 10 units, seeds 11–15) all ended
    in DONE without being moved again. Compared with their earlier logs by the cluster's trainer they print the
    same lines at every shared step, 167 to 206 lines a run, up to step 7,400–9,100
    (`copycheck/early/copy_check.txt`, 12:08; still a first look, the gate runs at scoring).
  - **No run was continued from a save on an A100,** and none can be now: no run of this stage is left on Run:ai.
    By the fourth amendment the reading will say that resume was checked on the 3090 only. I stopped
    `first_use295.sh continue` at 12:07 (my own background task; its last line 12:06, "continued 0").
  - The watcher (`wait295b.sh`, PID in `wait.pid`) is alive. When CREATE's five end it copies them back and
    starts `score295.sh` (the copy check first, then the bundles and `run/read.txt`).

## The read (22 Dec, 14:24; `run/read.txt`, `run/scores.json`; recorded 14:30)

- **How the runs came in.** CREATE's job 39468073 finished its five runs (× 0.2, 10 units, seeds 6–10) by 13:47.
  The watcher copied all 60 back at 13:50 (checksums equal) and started `score295.sh`; "STAGE 295 SCORED" at 14:24.
  - 35 runs finished on Run:ai only, 5 on CREATE only, and 20 on both. Those 20 are identical file for file.
  - Nothing is left queued or running on either cluster. Run:ai still lists the twelve finished job objects (11
    Completed, 1 Failed); deleting them needs the user's word.
- **Gates.**
  - G1 passes: 38 job starts, none on anything but an A100; all 60 logs end with DONE at step 20,000.
  - G2 passes: S1's twenty codes and the main bank's ten 8-unit codes give the table under "Known before these
    rules" again.
  - G3 passes: five runs finished under the copy (× 0.4, 10 units, seeds 11–15). Each was compared with the log
    of its earlier start under the cluster's own trainer, 167 to 206 lines a run, up to step 7,400–9,100: no pair
    differs.
  - **No scored run was continued from a save.** The resume path was never used on an A100, so by the fourth
    amendment it stays checked on the 3090 only, and no number here depends on it.

| dose | units | sulcal held | burden held | complete | R1's word | s | b | sulcal's median read |
|---|---|---|---|---|---|---|---|---|
| × 0.05 (S1) | 8 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .99 | .00 | −.08 |
| × 0.05 (S1) | 10 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .99 | .00 | −.10 |
| × 0.1 | 8 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .99 | .00 | −.07 |
| × 0.1 | 10 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .99 | .00 | −.10 |
| × 0.2 | 8 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .99 | .00 | −.08 |
| × 0.2 | 10 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .99 | .00 | −.10 |
| × 0.4 | 8 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .92 | .05 | +.06 |
| × 0.4 | 10 | 0 of 10 | 10 of 10 | 0 of 10 | not learned | .91 | .05 | +.06 |
| × 1 (main bank) | 8 | 10 of 10 | 7 of 10 | 6 of 10 | learned | .16 | .55 | +.76 |

- **R1.** At 10 units the words by dose are: not learned, not learned, not learned, not learned, learned. They do
  not step down, so they are **in order**.
- **Qualifying doses:** none (no new 10-unit cell reads "learned").
- **R2:** not read. **R3:** not read.
- **R4: not decided** (no new dose qualifies). The rule under test, "a code with room for one part too few drops
  the weakest part it could otherwise learn; a part below what the recipe learns is absent at any width", is
  untested in its first half. Its second half is what every new cell shows: 0 of 60 codes hold sulcal, and two
  spare units change nothing (0 of 30 at 8 units, 0 of 30 at 10).
- **One more dose, by the rule fixed before any run:** the geometric mean of × 0.4 and × 1, **× 0.63**. Not
  built when this was read; the user gave the OK at 15:04 (see the fifth amendment). The rule allows no dose after it.

### Described, no verdict

- **Held at other bars.** At .30 and at .50 the counts are the same as at .40 in every cell (0 of 10 at each new
  dose, 10 of 10 on the main bank). No cell sits near a line.
- **A trace at × 0.4.** Up to × 0.2 sulcal's reads stay at the level of a code that holds none of it (−.16 to
  −.04). At × 0.4 all twenty are at or above −.01 (8 units .01 to .11, 10 units −.01 to .10). So the code begins
  to carry a little of it there, far below the bar, and the same at both widths.
- **The scans hold it.** The supervised reader finds sulcal's own part in the scans at .65 (× 0.1), .70 (× 0.2)
  and .74 (× 0.4), each in the lower view (gate B3). The codes' median reads at the same doses are −.10 to +.06.
  So the loss is in what the recipe learns, as in S1.
- **Burden against sulcal at 8 units** (the lead from stage 279). In every cell where sulcal is out, burden is
  held in 10 of 10 codes and reads .63 to .70 (the cell's mean). On the main bank, where sulcal is in, burden is
  held in 7 of 10 and reads .55. This is across doses and not a test within one dose; it agrees with the
  picture that sulcal, once learned, takes room that burden needs at 8 units.
- **Image effect does not say what is learned.** By the banks' gates sulcal's total image effect is 1.8, 3.7 and
  8.2 times burden's at × 0.1, 0.2 and 0.4. Burden is held in 60 of 60 of these codes and sulcal in none.
- **Against stage 297's recorded readings** (another session's; its amendment A1, written before these banks were
  built). Total change said 8–10 of ten at every new dose. Peak said 3–7 at × 0.1 and 8–10 at × 0.2 and × 0.4.
  Change per voxel said 0–2 at × 0.1 and 3–7 at × 0.2 and × 0.4. The result is 0 at all three, which that table
  calls "neither, and the transition is later than any per-voxel measure says". Change per voxel is the nearest:
  its value at × 0.4 (.056) is just under its upper cut (.060). I changed no file of stage 297.
- **When sulcal comes in during a run** (corrected 22 Dec 15:22; I had written that this cannot be given, because the
  log lines do not print it. Each run's `report.json` holds it). The trainer's own read at each evaluation: the
  whole factor, linear, lower view, median of ten seeds. The whole factor includes what temporal, its parent,
  predicts, so a code with none of sulcal's own part still reads about .25.

  | dose | units | 2,000 | 6,000 | 10,000 | 14,000 | 18,000 | 20,000 |
  |---|---|---|---|---|---|---|---|
  | × 0.05 (S1) | 10 | .05 | .25 | .27 | .27 | .27 | .27 |
  | × 0.1 | 10 | .07 | .24 | .26 | .26 | .26 | .26 |
  | × 0.2 | 10 | .06 | .22 | .24 | .24 | .23 | .22 |
  | × 0.4 | 8 | .05 | .15 | .20 | .21 | .23 | .22 |
  | × 0.4 | 10 | .05 | .16 | .17 | .19 | .19 | .19 |
  | × 1 (main bank) | 8 | .05 | .21 | .57 | .67 | .71 | .75 |

  On the main bank it climbs from step 6,000 on. At × 0.4 it is flat from about step 10,000 to the end, so nothing
  there looks like a part that is only late (plain explanation 1), though 20,000 steps cannot rule it out.

### Against my expectation

- × 0.1 not learned: right. × 0.2 "even odds": it is 0 of 10. × 0.4 "learned": wrong, 0 of 10 at both widths.
- "The extra dose will probably be needed": right. "Not decided" was one of the two readings I gave one in three.
- The transition lies between × 0.4 and × 1, later than I and every stored image measure put it.

### What it leaves open

- Whether there is a dose where sulcal is learned in some seeds, and whether spare units help there. Only the
  extra dose can say, and it may itself read "learned" or "not learned" and leave R4 "not decided" by the rules.
- Plain explanations 1 and 2 above still stand for the new doses: "not learned" means not by step 20,000, and at
  low doses the scans hold less of the part (.65 to .74 by the supervised reader in the lower view, against .78
  at × 1).
- One recipe, one feature, ten seeds per cell, the same seeds in every cell.

### Room for the extra bank (checked 14:28; nothing removed)

- A dose bank is 6.8 GB. The PC has 5.6 GB free, so it cannot be built here unless something goes. The three
  finished dose banks take 20.4 GB on the PC; each also sits in the Run:ai checkout and in CREATE's scratch tree,
  and `build279.py` rebuilds them. Removing any of them needs the user's word.
- CREATE's scratch holds 179 of 200 GB; Run:ai's store has 14 TB free.

## The training checked, at the user's request (22 Dec, 15:04–15:16): no fault found

The user: "first check thatthe training was all correct and there was no issues there, and then if that passes build
and queue the new bank". Checked from the raw files, not from the watcher's lines. `audit295.py` repeats it.

- **What ran.** The 60 recorded commands are one command but for bank, width and seed, each equal to what the run's
  name says, and the same as stage 279's S1 and main-bank runs. The trainer on both clusters is still 69506dc92387.
  Five runs (× 0.4, 10 units, seeds 11–15) used stage 301's copy with `--resume-every 1000`, as the fourth
  amendment says. Every start was on an A100.
- **What it ran on.** Fresh checksums: each of the three banks is the same on the PC, Run:ai and CREATE (25 files).
  All have the main bank's latents, voxels and graph. In the arrays the trainer opens (T1, FLAIR and both residual
  channels) the change against S1 grows with the dose in every channel; every value is finite.
- **How it trained.** 400 loss lines and 11 evaluations a run, steps in order, no repeat, no NaN. The losses follow
  the reference runs' at every point looked at (contrastive loss at step 20,000: .29–.32 at 8 units against .31 for
  S1 and .28 for the main bank; .24 at 10 units against .26 for S1).
- **Repeated starts agree.** 25 other starts of these runs exist (20 finished on the other cluster, 5 cut short on
  Run:ai). Over 8,440 shared lines none differs, besides gate G3's five.
- **The right models came back.** All 60 models equal a finished copy on the cluster that trained them; 60 different
  models; the 20 trained twice are equal. Their `report.json` files differ between the clusters only in the
  evaluation's rounding (1e-7 or less for the code's reads, 3e-4 for one read of the pooled features).
- **The scoring read the right codes.** Every bundle comes from its own run at step 20,000, holds the main bank's
  test subjects and factors, and has no dead unit. Three bundles made again from the saved models equal the stored
  ones exactly. A reader written separately (its own kernel ridge) gives the same picture on 14 codes: sulcal .05 to
  .12 at × 0.4, −.02 to −.01 at × 0.1, .79 to .84 on the main bank at 10 units.
- **Not covered.** No finished run was trained again from the start on a third machine. The 35 runs finished on
  Run:ai only and the 5 on CREATE only have no finished twin; they rest on the same trainer, banks and checks.

## The fifth amendment (22 Dec, 15:22; before the extra bank is finished and before any run on it): × 0.63

- **The dose** is the rule's: the geometric mean of × 0.4 and × 1, .63246 (`bank_causal_nofield_fixedpos_s295a63`,
  letter a63). Same builder, same gates B0–B3 (B2's order is read over all four new doses), 8 and 10 units, seeds
  6–15: twenty runs. Rules R1–R4 stand as written and are read again over all doses once these runs are in. **No
  dose follows, whatever it reads.**
- **The first reading is kept** in `run/first/`. The scorer requires that its 90 codes read the same again.
- **Where it trains: both clusters, the same run names,** as the first 60; whichever finishes a run first supplies
  it, and a run finished on both must be the same file.
  - Run:ai: four jobs of five trainers, stage 301's copy from the first start (job script 2, unchanged), with
    `--backoff-limit 50`. Without that option a job dies at its sixth stop, as `a20-10-a` did.
  - CREATE: two jobs of ten trainers, the recipe's own trainer (`create/job_extra.sbatch`; it differs from
    `job.sbatch` only in the bank it accepts), limit five hours.
- **Gate G3 for this dose.** These runs have no earlier log by the cluster's own trainer, so there the gate rests on
  × 0.4's five runs. The copy is checked on this dose by the pairs finished on both clusters: their models must be
  equal. If such a pair was continued from a save on Run:ai, it also tests resuming on an A100. If a pair differs,
  every run trained by the copy is supplied by CREATE's or trained again. A run supplied by the copy alone, with no
  twin, is named in the reading.
- **Room.** The PC's twelve scan arrays of bank A10 were removed at 15:16 (the user's OK; `removed_a10.txt` holds
  the checksums). Full copies stay on both clusters. CREATE's scratch has 8.1 GB free of 200, so the copy there
  leaves out the four validation scan arrays, which the trainer never opens.
- **Expectation (mine, low confidence).** At 10 units: learned 45%, learned in some seeds 30%, not learned 25%. R4
  reads something other than "not decided" about one time in four, because one dose alone passes R2 in only 43% of
  cases even if the main bank's width effect is there.

## The extra dose built and queued (22 Dec, 15:16–15:42; no run of it has started)

- **Built** 15:16–15:27 on the PC (`gates295.sh a63`, `gates_a63.log`); gates read 15:31 (`gates.txt`). The three
  earlier banks' gate values are unchanged.

  | bank | dose | B1: redrawn subjects | B2: burden's E against the main bank's | B2: sulcal's E (T1 / FLAIR) | times burden's | B3: sulcal read from the scans |
  |---|---|---|---|---|---|---|
  | A63 | × 0.63246 | 0 | 1.004 | 13.64 / 52.28 | 15.3 | .76 (lower view) |

  B0 passes again (`build279.py` is the committed file, its test passes); sulcal's E rises over all four doses.
- **Copied** 15:31–15:36: Run:ai 25 files, CREATE 21 files (without the four validation scan arrays), all checksums
  equal (`copy_a63_runai.log`, `copy_a63_create.log`). CREATE's scratch now holds 198.3 of 200 GB; twenty runs take
  about 0.1 GB.
- **Submitted.** Run:ai 15:38: `burden-s295-a63-{8,10}-{a,b}` with `--backoff-limit 50` (`submit_a63_runai.log`); all
  A100s were in use, so the four wait for a GPU. CREATE 15:41: jobs 39490604 (8 units) and 39490605 (10 units)
  (`submit_a63_create.log`). `submit_extra295.sh` makes the checks of the first submissions again first.
- **Tested on the PC:** the recipe's own trainer (69506dc92387) on the bank without the validation arrays. Before
  CREATE's jobs went in it had loaded the bank and made its first evaluation; it then trained its 60 steps to DONE
  (loss 12.11 at step 50; the reference runs at 10 units: 12.1 to 12.2).
- **State at 15:44.** Run:ai lists the four jobs as "Failed" with "issues with your connection to the cluster". That is
  the known false report: each has a pod waiting for an A100 and no failure event. CREATE estimates 29 Dec for both
  jobs; its estimates have been far too late before (stage 295's own six jobs waited 1 to 13 hours).
- **Watcher** `wait295b.sh a63` (PID in `wait.pid`, lines in `wait.log`): follows both clusters, copies each finished
  run back, compares checksums, then starts `score295.sh`. Started 15:41, replaced 15:43 by the same script with a
  limit of 240 hours instead of 60, in case the queues last over the holidays.
- **Scoring, changed before any of these runs exists:** `score295.py` and `copy295.py` know a63; with it the rules
  place no further dose; one more gate requires the first reading's 90 codes to read the same (within .0001). 15 and
  10 tests pass. `audit295.py a63` repeats the training check on the new runs once they are back.

## The second read, with × 0.63 (23 Dec, 03:37; `run/read.txt`, `run/scores.json`; recorded 03:46)

- **How the runs came in.** All 20 finished on Run:ai between 22 Dec 21:20 and 23 Dec 03:21, after 21 job starts. CREATE's two
  jobs never started. The watcher copied the runs back at 03:30 (checksums equal) and scored them.
- **Gates.** G1: 59 job starts in all, none on anything but an A100; every log ends with DONE at step 20,000. G2 passes. The
  first reading's 90 codes read the same again. G3 passes on × 0.4's five runs, as before; × 0.63's runs have no earlier log
  to compare.

| dose | units | sulcal held | burden held | complete | R1's word | s | b | sulcal's median read |
|---|---|---|---|---|---|---|---|---|
| × 0.63 | 8 | 1 of 10 | 10 of 10 | 0 of 10 | not learned | .68 | .17 | +.31 |
| × 0.63 | 10 | 5 of 10 | 10 of 10 | 5 of 10 | learned in some seeds | .73 | .09 | +.46 |

- **R1:** in order at 10 units. **No dose qualifies, so R2 and R3 are not read, and R4 is "not decided".** The extra dose was
  the only one the rules allow. The stage ends here.
- **Supplied by stage 301's copy alone, with no unbroken twin** (the fifth amendment asks for the names): all twenty, seeds
  6–15 at 8 and at 10 units.

### Described, no verdict

- **At this dose spare units seem to help (a lead).** Complete codes: 5 of 10 at 10 units, 0 of 10 at 8 (Fisher's exact test,
  one side, p = .016). Sulcal held: 5 against 1 (p = .070). R2 is not read here, because the dose does not qualify.
- **At 10 units the codes fall in two groups:** five read sulcal at .56 to .63 and five at .27 to .35. At 8 units there is one
  group, .22 to .41. At a bar of .30 the counts are 6 and 5, at .50 they are 5 and 0.
- **Where sulcal is learned nothing is given up:** those five 10-unit codes hold all seven factors. Burden is held in 10 of 10
  at both widths (median .67 at 10 units, .55 at 8).
- **What the 8-unit codes lack is sulcal** (its share of the lost direction .68, burden's .17). On the main bank it is burden
  (.55, sulcal's .16). That is the direction the general rule predicts, but R3 is not read here.
- **Burden against sulcal inside one dose:** no clear trade. Over the ten 8-unit codes their reads go against each other
  weakly (Spearman −.42, p = .23); at 10 units they do not (+.26).
- **The count depends on the training length.** The trainer's own read (whole factor, linear, lower view, median):

  | × 0.63 | 2,000 | 6,000 | 10,000 | 14,000 | 18,000 | 20,000 |
  |---|---|---|---|---|---|---|
  | 8 units | .05 | .13 | .20 | .22 | .24 | .25 |
  | 10 units, the five that hold it | .07 | .13 | .30 | .45 | .54 | .58 |
  | 10 units, the other five | .06 | .11 | .15 | .17 | .20 | .22 |

  The five learners start to climb at about step 8,000 and are still climbing at the end (+.07 to +.18 over the last 6,000
  steps). Of the other five, three creep up (+.04 to +.08) and two do not. So this says what is learned by step 20,000; longer
  training could raise the 5.
- **The scans hold it:** the supervised reader finds sulcal's own part at .76, as at × 0.4 (.74). Its total image effect is 15
  times burden's.
- **Stage 297's three image measures** (peak .144, change per voxel .067) all say 8–10 of ten here. It is 5, so each still puts
  the transition too early.

### The runs checked (`audit295.py a63`; no fault)

- Every command is the recipe's with its own bank, width and seed; 400 finite loss lines, 11 evaluations and DONE in each log;
  each model equals the finished copy on Run:ai; fifteen earlier starts, cut short before their first save, print the same
  lines (119 shared); every bundle comes from its own run and the main bank's subjects.
- A kernel reader written separately (stage 302's `audit302.py`) finds the same five 10-unit codes. At 8 units it counts 0, not
  1: seed 13 sits on the line (.41 by the study's reader, .37 by this one). Both counts read "not learned". Largest
  difference: .04.

### The restarts: checked, a continued run is the same run (closed 23 Dec, 10:25)

- Run:ai stopped these jobs often. **Every × 0.63 run was continued from a save:** at 8 units seeds 6, 7 and 9 once, 8 and 10
  three times, 11–15 five times; at 10 units seeds 6–10 five times, 11–15 once.
- By design a continued run is the same run. That was shown byte for byte on the PC's RTX 3090 (stage 301; part D of this
  stage's test), never on an A100. These logs cannot show it: when a run continues, the lines it had printed after its last save
  are cut. The fifth amendment counted on runs finished on both clusters for this. There are none, because the watcher keeps
  CREATE from training what Run:ai has finished. I should have kept a few runs off that list from the start.
- **One pattern, perhaps chance:** at 8 units the runs continued more often read sulcal higher (Spearman +.68, p = .03, ten
  runs, one of several looks). At 10 units there is nothing like it: 3 of the 5 runs continued five times hold sulcal, 2 of
  the 5 continued once. The seeds do not explain it (the same seeds at × 0.4, where nothing was continued: +.26, p = .47).
- **The check, set up 23 Dec 03:45.** CREATE's queued 8-unit job (39490604, submitted with this dose on 22 Dec; expected start
  24 Dec 12:00) now trains four of these runs from start to end: seeds 6, 8, 11 and 13. For that I took their names off the
  list of finished runs there (`done_elsewhere.txt`; the full list is kept as `done_elsewhere_all20.txt`). Nothing new was
  submitted. The 10-unit job (39490605) will find nothing to train and end at once. `twins295.sh` (PID in `twins.pid`, lines
  in `twins.log`) waits for the four and writes `run/twins.txt`.
- **What follows was fixed in the fifth amendment.** Four equal models: a continued run is the same run on these GPUs too. If a
  pair differs, every run of × 0.63 is trained again unbroken, and this second read is void until then.
- **The answer (23 Dec, 10:25; `run/twins.txt`; recorded 10:26): all four are equal, so the second read stands and nothing is
  trained again.** CREATE started the job at 08:40, a day earlier than expected, and trained the four from step 0 to 20,000 in 94
  minutes with no restart. Each `model.pt` is byte for byte the one Run:ai made from the run it had continued once (seed 6),
  three times (8) or five times (11, 13), and every log line the two copies share is the same. The two clusters' A100s therefore
  compute the same run, stopped or not. The pattern above (more restarts, higher reads) is chance: an unbroken run reads the
  same. The 10-unit job found nothing to train and ended after a second (08:42). Not covered: no 10-unit run was repeated; they
  use the same trainer and the same kind of save.

### Against my expectation

- At 10 units I gave "learned" 45%, "learned in some seeds" 30% and "not learned" 25%. It is the second. "Not decided" was my
  likeliest reading (three times in four).

### What the stage says in the end

- With this recipe sulcal is never learned up to × 0.4, in half of the seeds at × 0.63 if the code has two spare units, and
  always at × 1. How visible it is in the scans does not say where that change comes.
- The general rule's second half is well supported for sulcal: below its threshold a part is absent at both widths (0 of 80
  codes from × 0.05 to × 0.4). Its first half (with room for one part too few, the weakest learnable part is dropped) is still
  untested by the rules; × 0.63 only points that way.

## Files

- `chance295.py`, `chance.txt` (the chance figures above).
- `design295.py`, `design295.png` (a picture of the design, drawn 21 Dec 14:55 at the user's request; no result).
- `create/job.sbatch`, `create/copy_banks.sh`, `copy_create.log`, `submit_create295.sh`, `submit_create.log`,
  `wait295b.sh` (the watcher from 22:39), `logs/create_jobs.txt`.
- `gates295.sh`, `gates295.py`, `gates/`, `gates.json`, `gates.txt`, `gates.log`; `runai/job.sh`,
  `runai/copy_banks.sh`, `copy.log`; `submit295.sh`, `submit_a*.log`; `wait295.sh`, `wait.pid`, `wait.log`;
  `score295.py`, `score295.sh`, `test_score295.py`; later `logs/`, `run/scores.json`, `run/read.txt`.
- The fourth amendment: `runai/job_resume.sh`, `runai/test_job_resume.sh`, `switch295.sh`, `switch.log`,
  `copy295.py`, `test_copy295.py`, `first_use295.sh`, `first_use.log`, `first_continue.log`; `copycheck/` (Run:ai's logs as
  fetched), `run/copy_check.json`, `run/copy_check.txt`. On the cluster: `stage301/`, `stage295/job_v1.sh`,
  `stage295/aside/`.
- The fifth amendment: `audit295.py` (the training check), `removed_a10.txt`, `run/first/` (the first reading, kept),
  `gates_before_a63.json`, `gates_a63.log`, `gates/a63/`, `copy_a63_runai.log`, `copy_a63_create.log`,
  `create/job_extra.sbatch`, `submit_extra295.sh`, `submit_a63_runai.log`, `submit_a63_create.log`.
- The check of the restarts: `twins295.sh`, `twins.pid`, `twins.log`, `run/twins.txt`; CREATE's four logs in `logs/create_*s295a63*`.
