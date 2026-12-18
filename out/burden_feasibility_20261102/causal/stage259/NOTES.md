# Stage 259: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 259: does the matched width become reliable when stage 250's codes train ten times as long on the 20,000 subjects? One arm, ten seeds (rules written 18 Dec 09:08, before this stage's code or any of its results; the training design was changed at 09:18, still before any code, see "Changes before any result"; session 097eb1a4, which ran stage 250; the user: "Write the rules"; nothing goes to Run:ai without the user's OK)

- **The question, and what it decides.**
  - Stage 250 trained the frozen recipe at the matched width (8 units for the main bank's 7 shared factors) on 20,000
    synthetic subjects in place of 2,000. At the recipe's 20,000 steps, 4 of 10 codes were complete, against 6 of 10
    on 2,000. By its rule, claim C4 ("No change to training makes the matched width reliable") stands.
  - That reading holds for equal steps only. Each of the 20,000 subjects was seen about 32 times, not 320. The codes
    were still improving at the last step, and burden entered later than on 2,000 subjects.
  - This stage trains the same ten codes on, to 200,000 steps. Each subject is then seen as often as in the reference.
  - The answer decides whether C4 can name the subject count as a control without the limit "at the same number of
    steps". A draft for each outcome is at the end of these rules.
- **Terms.** As in stage 250 (`causal/stage250/NOTES.md`).
  - **Own part:** the variation of a factor that its causes do not explain.
  - **Complete (the non-linear reading, the paper's criterion):** kernel ridge reads every direction of the seven own
    parts, and every direction of the ventricle–burden plane, at R² ≥ .40 in both views (stage 96's rule).
  - **Holds (the linear reading):** the same two values at ≥ .40 with a linear readout.
  - **The reference:** stage 76 B's ten codes. 8 units, 2,000 subjects, 20,000 steps, seeds 6–15, A100s. 6 of 10
    complete, 5 of 10 hold.
  - **Block:** 20,000 steps of training that start from the last model of the block before.
- **Known before these rules.**
  - Stage 250's readings. On 20,000 subjects at 20,000 steps, 4 of 10 are complete (s7, s8, s10, s14) and 3 hold. Five
    of the six others lack burden's own part, and one lacks sulcal's.
  - The trainer's own reading of burden first passed .75 at steps 10,000–18,000 in the four complete codes, and never
    in the six others. On 2,000 subjects it passed .75 at steps 6,000–12,000 in all ten.
  - Of the six failures, s11 and s13 are close (weakest own part .38 and .35) and s12's burden reading was rising. s6,
    s9 and s15 had been flat for 8,000 steps. But s14 was flat for 6,000 steps before it rose.
  - Those codes do not memorise: they find a training subject's other view as often as a test subject's.
  - On 2,000 subjects longer training helps slowly and not always (finding 4). Of two failing seeds, one was repaired
    by 60,000 steps (by the linear rule) and the other still fails at 400,000.
  - Those longer runs were continued from a saved model with `--init-run`. That takes over the network and its pooling
    only. The prediction term's two linear maps start again at random. In stage 86's two runs the prediction loss then
    doubled (.34 to .73) and needed 4,000–5,000 steps to come back; the trainer's evaluations 10,000 steps later were
    .00–.01 lower and after 20,000 steps unchanged (read 18 Dec from its logs).
  - In S16's simulation a fixed 20,000 subjects gave complete codes in 3 of 3 (stage 250's size check).
- **Expectation:** more codes complete than at 20,000 steps, because burden arrives late, but not a reliable width.
  6–8 of 10, most likely 7. Nine or ten would surprise less than it would have in stage 250.

#### The rule

- **Rule R259**, on K, the number of the ten codes that are complete at 200,000 steps:

  | K of 10 | reading | claim C4 |
  |---|---|---|
  | 9 or 10 | on ten times the subjects, each seen as often as in the reference, the matched width is reliable | must be reworded (draft B) |
  | 8 | unresolved | is limited to 2,000 subjects (draft C) |
  | 7 or fewer | not reliable even so | stands, with both controls (draft A) |

- The cuts are stage 250's, for its reasons. C4 already counts 7 of 10 as not reliable (AnInfoNCE, the Euclidean
  loss), and what the paper calls reliable, the 10-unit codes, is 15 of 15.
- **The linear reading** gets the same cut and is reported beside. If the two disagree, the non-linear one decides.
- **Chance.** How often ten seeds give this many, if the true rate is:

  | complete codes | .4 (stage 250) | .6 (the reference) | .7 | .8 | .9 |
  |---|---|---|---|---|---|
  | 8 or more | 1.2% | 16.7% | 38.3% | 67.8% | 93.0% |
  | 9 or more | .2% | 4.6% | 14.9% | 37.6% | 73.6% |
  | 10 | .0% | .6% | 2.8% | 10.7% | 34.9% |

- **What rule R259 does not say.**
  - 9 of 10 does not show a rate of .9: a true rate of .8 gives 9 or 10 in 38% of cases. It says that C4 can no longer
    be written as it is.
  - 9 of 10 does not show that the subjects did it. Ten times the steps came with them (plain explanation 2).
  - 9 of 10 against the reference's 6 of 10 is not a proven difference (one-sided Fisher p = .15). Stage 250's 4 of 10
    are the same ten runs earlier in training, not a second sample, so no test is made against them.
  - 7 or fewer does not say that more subjects do nothing. A rise to 7 or 8 in 10 would not be seen as one.
- **Read once, at 200,000 steps.** The earlier blocks are scored and described (K after each block). They decide
  nothing. If the user stops the chain early, the reading names the length reached and is not rule R259.
- **Settled?** (described) K at 160,000, 180,000 and 200,000 steps, and the change in the trainer's evaluations over the
  last 2,000 steps (stage 250 at its end: +.014; the reference: +.003).
- **Paired by seed** (described): each seed's verdict at 20,000 steps beside its verdict at 200,000, the seeds that
  change, and the block in which each changed.

#### Plain explanations, named first

1. **Chance**, as above. Which seeds succeed is a lottery; only the count is read.
2. **Longer training alone, not the subjects.** Against the reference the arm changes two things: ten times the
   subjects and ten times the steps. A gain could be the steps' doing. On 2,000 subjects longer training repaired one
   of two failing seeds. The arm that separates the two is the reference's ten seeds trained to 200,000 steps on the
   2,000 subjects. It is named here and not run. It is worth running only after a gain.
3. **The restarts.** The chain is not one unbroken run. Every block draws new random numbers, and the first block
   also starts the optimiser afresh (see Training). Listed, for all 90 block starts: the prediction loss over the first
   50 steps beside the last value of the block before (a start that carries its state keeps it; a plain restart doubles
   it); the change in the trainer's evaluations over each block's first 2,000 steps beside its other 2,000-step
   intervals; and how many codes first read burden at .75 in a block's first 2,000 steps (1 in 10 expected if restarts
   do nothing).
4. **Closer neighbours**, as in stage 250: among 20,000 subjects the 31 nearest are closer. This is still not
   separated from the subject count. The arm with 310 neighbours stays named and not run.
5. **Memorising comes back.** With 320 passes the codes may learn their training pairs, as the reference does a little
   (.073). Listed per block: how much more often a training subject's other view is found than a test subject's.

#### Training

- **Start:** stage 250's ten final models (20,000 steps), in the cluster checkout.
- **Nine blocks per seed,** ending at 40,000, 60,000, … and 200,000 steps. Each block is the frozen recipe with stage
  250's flags and bank (`bank_causal_nofield_fixedpos_n20k`): 20,000 steps, evaluations every 2,000, started from the
  block before with `--init-run`.
- **Each block carries its state over.** Nine plain `--init-run` starts would scramble the prediction term for about a
  fifth of the training (see "Known"). So a block also takes over the prediction maps, their whitening, the momentum
  copy that makes the prediction targets, and the optimiser's state. Only the random draws start anew.
  - For this the stage runs its own copy of the cluster's tracked trainer (`warm.py`, sha256 69506dc9…), with one
    added option, `--carry-state`. Stages 77 and 93 ran their own copies the same way (`runai_warm.sh` with `WARM=`).
  - Without the option the copy must do what the tracked trainer does. Tested before submission: the two files differ
    only in lines that the option guards, and a short run of each gives the same model.
  - The first block is the exception. Stage 250 saved the prediction maps and their whitening, but no optimiser state
    and no momentum copy. Its first block starts those two afresh.
- **Seeds.** Block b of seed s runs with `--seed` s + 1000 b (b = 1 for the block that ends at 40,000). With the same
  seed every block would replay the same anchor subjects and the same shifts.
- **Why blocks.** Run:ai moved one of stage 250's jobs after 4 h 22 min, and a moved job starts its unfinished runs
  again from their first step. One 180,000-step run could lose a day and a half each time. In blocks a move costs one
  block at most, because a finished block (its log ends in DONE) is skipped. Fixed blocks also give every seed the
  same training whatever the scheduler does.
- **Jobs:** two A100 jobs of five seeds side by side, as in stage 250 (`burden-s259-a`, seeds 6–10; `burden-s259-b`,
  seeds 11–15). A100s only, the reference's GPU type.
- A block that crashes is run again with the same seed and flags.

#### Gates, before anything is read

- **G1, the chain is whole.** Every block's log ends in DONE. Each block's first evaluation (at its step 0) repeats the
  last evaluation of the block before, which it does only if it started from that block's model: the median difference
  over the 21 measures is at most .0001. Exact repeats are expected, and any that are not exact are listed.
- **G2, only the length changed.** Each block's recorded settings equal stage 250's, but for the output folder, the
  seed, the starting model and the carry option.
- **G3, A100s only.** Read from each job's pod table and events. Every move or restart is reported.
- **G4, the scoring has not changed.** Scored again in the same calls, the reference reads 6 complete and 5 holding, and
  stage 250's codes 4 and 3. If not, nothing is read.

#### Scoring

- On the PC, with stage 250's tools unchanged: bundles on the 1,000 test subjects, `pool_check.py detect` (linear) and
  `nonlinear_complete.py measure` (non-linear). Every block's ten codes are scored.
- Stage 250's described checks (`describe.py`) are repeated at 200,000 steps: what each code keeps, the trainer's
  evaluations, and when burden is first read.

#### Order, cost and limits

1. These rules. Then the code, a stand-in test and a dry run. **Stop and ask the user.**
2. On the user's OK: the two A100 jobs. Stage 250's jobs took 4.1–4.6 hours per 20,000 steps, so about 37–42 hours each
   if they are never moved (an estimate), after the wait for A100s (7 hours last time).
3. Scoring on the PC: stage 250's ten codes took 11 minutes, so under two hours for all nine blocks (an estimate).

- One bank, one larger size, one width, one GPU type, ten seeds, one length. Nothing here is about ADNI scans.
- Blocks are not an unbroken run: the random draws start anew in each, and the first block's optimiser too (plain
  explanation 3).
- What follows: K ≥ 9, propose the separating arm (explanation 2). K = 8, the user chooses between ten more seeds and
  stating the limit. K ≤ 7, nothing more is trained.

#### Draft wordings of C4, one per outcome (K and L: complete and linearly holding codes of the ten at 200,000 steps)

`paper/CLAIMS.md` is not edited by this stage. Each draft gives the claim, what is added to its evidence, and its
status.

- **Draft A, K ≤ 7: C4 stands.**
  - Claim: "No change to training makes the matched width reliable. Neither does ten times the training subjects, at
    the recipe's length or with every subject seen as often as before."
  - Added evidence: "On 20,000 training subjects in place of 2,000, 4 of 10 are complete at 20,000 steps and K of 10
    at 200,000 (linear 3 and L of 10), against 6 of 10 (5 of 10) at the same seeds and GPU type (stages 250, 259)."
  - Status: "FROZEN. One bank, 5–10 seeds per variant; one larger training set; the longer run was trained in blocks of
    20,000 steps that carry their state over."
- **Draft B, K ≥ 9: C4 is reworded.**
  - Claim: "At the recipe's length no change to training makes the matched width reliable, and neither does ten times
    the training subjects. Ten times the subjects trained ten times as long does."
  - Added evidence: "On 20,000 training subjects, 4 of 10 are complete at 20,000 steps and K of 10 at 200,000 (stages
    250, 259). Not separated: the subjects from the longer training (on 2,000 subjects longer training repaired one of
    two failing seeds), and less memorising from closer neighbours in the batches."
  - Status: "REWORDED. One bank, ten seeds, one larger size, one length."
  - Elsewhere: as stage 250's draft B (C1, T2, M1, "missed in practice"), with the training length named beside the
    subject count. The separating arm should run before the paper says which of the two it is.
- **Draft C, K = 8: open.**
  - Claim: "On 2,000 training subjects, no change to training makes the matched width reliable. Whether ten times the
    subjects, each seen as often, does is open."
  - Added evidence: "On 20,000 training subjects, 4 of 10 are complete at 20,000 steps and 8 of 10 at 200,000. Ten
    seeds cannot tell that from 6 in 10 or from 9 in 10 (stages 250, 259)."
  - Status: "PENDING on ten more seeds, or a LIMIT stated in the paper."
- **If the two readings disagree:** as in stage 250. K ≥ 9 and L ≤ 8: draft B, with "all seven factors are kept, but
  only L of 10 codes show them to a linear readout". K ≤ 8 and L ≥ 9: check the readouts before writing anything.

#### Files

In `causal/stage259/` (the cluster gets `job.sh` and `warm.py` in its own `stage259/` folder, with a link `reference`
to the recipe's reference folder, because the trainer reads its fixed settings beside itself; stage 77 did the same):

- `warm_tracked.py`: the cluster's tracked trainer, fetched 18 Dec (sha256 69506dc9…). The PC's `warm.py` is newer.
- `warm.py`: that file plus `--carry-state`. `warm.diff`: the difference, 39 added lines and none removed.
- `job.sh SEEDS`: the chain of nine blocks for each seed, side by side.
- `submit.sh`: the checks, the copies and the two submissions. `DRY=1` only prints.
- `wait.sh`: follows the jobs, prints each block's start, copies the blocks back, starts `score.sh`. `wait.sh copy`
  copies what is finished.
- `score.sh`: bundles, the linear and the non-linear reading in one call each, then `summary.py`. With `ENDS=` and
  `OUT=` it scores some blocks into another folder; that is described and never the rule.
- `summary.py`: gates G1, G2 and G4, rule R259, and the described lists.
- `progress.sh`, `progress.py` (added 18 Dec 12:46): a look while the jobs run. Fetches each block's `report.json`
  and prints the trainer's own evaluations per seed (`progress/progress.txt`, `.csv`, `.png`). Not the rule's reading.
- `interim.sh` (added 18 Dec 12:46): one pass per block end. Copies the finished blocks back, compares each copied
  model with the cluster's checksum, and runs `score.sh` on every finished end into `interim/`. Described only.
- `test_summary.py`, `test_job.py`, `tests.log`: 17 unit tests.
- `standin/`: the two stand-in tests on the PC's GPU and their logs.

#### Built and tested (18 Dec 09:19–09:38, before any submission; nothing is on the cluster)

1. **The trainer copy without the option is the tracked trainer.** The difference is 39 added lines, each either the
   option's definition or under `if a.carry_state`. Three short cold runs on the PC's GPU (20 steps, the recipe's
   flags, seed 6) give the same model, all 77 tensors with zero difference, and the same evaluations: the tracked
   trainer, the copy, and the copy with the option (which then only writes `carry.pt`). The tracked trainer run twice
   also repeats exactly, so the comparison means something.
2. **A carried start keeps the prediction term; a plain one scrambles it.** From stage 250's seed 6 model, 100 steps on
   the stand-in (the main bank's 2,000 subjects, which are the first 2,000 of the 20,000). Prediction loss over steps
   1–50 and 51–100: plain `--init-run` .545 and .541; maps and whitening carried (the first block's case) .261 and
   .154; everything carried (a later block's case) .154 and .160, after .154 at the end of the block before.
   - So the first block has a bump over its first 50 steps, from its fresh optimiser, and is level by step 100.
   - Stage 250's seed 6 ended at .181 on the 20,000 subjects. The stand-in's level is lower because its neighbours come
     from 2,000 subjects.
   - The first evaluation of the continued run on the PC equals stage 250's last one on the cluster to every printed
     digit (burden .603 / .593).
3. **The chain.** Seeds 6 and 7, three blocks of 100 steps, through the real `runai_warm.sh` and `job.sh`. Each block's
   log names what it carried; from the second block on that includes the optimiser, at steps 100 and 200.
4. **A simulated Run:ai move.** The same chain again, with every process killed during block 2 and the job started
   again. It skipped block 1, ran block 2 from its first step, and ended in the same models as the unbroken chain: all
   six blocks with zero difference, and the last block's `carry.pt` too.
5. **Unit tests, 17 of 17.** The summary on stand-in files: each outcome of the rule, a disagreement between the
   readings, blocks scored so far (described, not read), and a refusal for each gate (an unfinished block, a block that
   did not start from the one before, a changed setting, a wrong seed, a reference that reads differently). The job
   script with a stand-in wrapper: names, seeds and starts of all nine blocks, a failed block stopping only its seed,
   and refusals without the bank, the reference folder or stage 250's run.
6. **The wait script** on stand-in logs: counts per seed, each block's start line, and the copy back.
7. **Dry run of `submit.sh`.** All checks pass against the cluster: the tracked trainer's checksum, the wrapper, the
   bank's `READY.json`, stage 250's ten models equal on both machines and their logs finished, no job or block of these
   names, 11,055 GB free. It refuses an existing job name, an existing block name and a trainer copy that is not the
   tracked file plus the stored difference.
8. **The scoring script on the 20 codes that exist** (the reference and stage 250's, no block; into scratch). Its two
   calls give stage 250's stored scores again with zero difference. Gate G4 passes on them (6 and 5; 4 and 3). The
   summary says that the rule is not read, and gives stage 250's figures again: evaluations still rising by .014 over
   the last 2,000 steps, and no memorising (−.003).

#### A by-product for the earlier longer-training stages (read from old logs and job scripts; not a result of this stage)

- Every earlier continuation was a plain `--init-run` start: stage 65's 10,000 more steps (`run_pc.sh`), stage 81's
  40,000, stages 86 and 86b's 60,000 each, stage 93's 20,000 and stage 103's 200,000 (their job scripts).
- Each therefore began with the prediction maps reset. Stage 86's logs put that at 4,000–5,000 steps of a doubled
  prediction loss. That is nearly half of a 10,000-step continuation, about a fifth of stage 93's (all its arms alike,
  so its comparison of rates is fair), and under a tenth of the longer ones.
- Finding 4 ("Longer training helps slowly and not always") rests on these runs. Its long runs are little touched.
  "10,000 more steps repaired no seed" is the weakest of them on this count. Nothing is re-read here; whether the
  finding needs the note is the user's call.

#### Changes before any result

- **18 Dec 09:18, before any code of this stage existed: each block carries its state over.** The rules as first
  written (09:08) started every block with a plain `--init-run`, as stages 81, 86 and 103 did, and said that a restart
  "raised the main loss by about a tenth for a few hundred steps and left the evaluations unchanged". Reading stage
  86's logs further showed more: the prediction loss doubled and took 4,000–5,000 steps to come back, because
  `--init-run` starts the prediction maps at random. Nine such restarts are 36,000–45,000 of the 180,000 new steps.
  Changed: the training section, plain explanation 3, gate G2's list and draft A's status. Considered and not chosen:
  three plain blocks of 60,000 steps (no new code, but a Run:ai move could cost 13 hours of five runs, and 12,000–15,000
  steps would still be scrambled). The rule, its cuts and the drafts' claims are unchanged.
- **18 Dec 09:38, after the stand-in tests and before any submission: gate G1 gets a measured tolerance.** It said
  "digit for digit". On the stand-in, a block's first evaluation repeats the block before exactly on one machine. The
  same model read on the cluster's A100 and on the PC's GPU differs by a median of .000003–.000004 over the 21 measures,
  and in one unstable measure (the volume readout from the 448 pooled features) by up to .11. Models 2,000 steps apart
  differ by a median of .006 or more (stage 250's 90 pairs of evaluations). All blocks run on A100s, so exact repeats
  are expected; the tolerance keeps a harmless difference from blocking the reading.
- **18 Dec 09:43, before the submission: `wait.sh` made safe for a two-day wait** (it only watches and copies; nothing
  that trains or scores changed). One ssh call per poll, and a poll that fails is skipped. It now also ends when both
  job logs say the job ended. The "no log changed" stop needs two polls in a row and 600 minutes, because a job that
  Run:ai moves can wait hours for an A100. Tested on stand-in logs (five cases) and with one real poll.
- **18 Dec 12:46, after the submission: two looks at progress added** (the user: "is it possible to export the
  intermediate results and see if they are improving?"). Nothing that trains, scores or decides changed. When this was
  written, the trainer's evaluations of two seeds (6 and 15) had been looked at, and no block had finished.
  - `progress.sh`: the trainer's own evaluations, every 2,000 steps. A linear reading of each raw factor, so not the
    rule's reading (kernel ridge on each factor's own part).
  - `interim.sh`: the rule's scoring of each block end that all ten seeds have finished, through `score.sh`'s `ENDS`
    mode, which the rules already allowed as a description.
  - What the looks do not change: rule R259 is read once, at 200,000 steps, from all ten codes. No look stops, extends
    or changes a run. If a look ever leads to such a wish, that is the user's decision, and it is written here with
    its time before it is acted on.

#### Readings

**The submission (18 Dec 09:44; the user, asked whether to submit the two A100 jobs: "Submit it").**

- `submit.sh` passed every check and copied `job.sh` (5e81de62bc32) and `warm.py` (13dfbaf51574) to the cluster's
  `stage259/`, with the `reference` link. Its output is in `logs/submit.log`.
- Both jobs started at once, with no wait for an A100: `burden-s259-a` (seeds 6–10) at 09:44:14 and `burden-s259-b`
  (seeds 11–15) at 09:44:47, both on dgxa100-c.
- `wait.sh` runs on the PC from 09:45 (`wait.pid`, `logs/wait.log`). It copies the blocks back and starts `score.sh`
  when all 90 are done. At stage 250's speed that is about 20 Dec 03:00, if no job is moved (an estimate).

**The first block's start, on the real bank (read 18 Dec 09:50; this is a check of the tools, not a result).**

- All ten logs say "carried from …: prediction maps, whitening". Seed 6's carried whitening reads a target spread of
  1.98 / 1.98, as stage 250's last record of it does.
- Each first evaluation repeats stage 250's last one to every printed digit (seed 6: burden .603 / .593).
- Prediction loss, six seeds that had reached step 200: .26–.30 over steps 1–50, then .17–.20 over steps 51–100 and
  after. Stage 250's runs ended at .18–.22. So the first block has the short bump of its fresh optimiser, as on the
  stand-in, and no scrambled prediction term (a plain restart: about .5–.7 for thousands of steps).
- Not yet seen on the cluster: a start that also carries the optimiser. The second block, about 14:15, is the first.

**The second block's start, the first that also carries the optimiser (read 18 Dec 13:08; a check of the tools).**

- Seed 9 finished its first block at 13:04, after 3 hours 20 minutes, and its second block started at once.
- The log says "carried from …_to040k_s9: prediction maps, whitening, momentum copy, optimiser at step [20000]".
- Its first evaluation repeats the first block's last one to every printed digit (burden .601 / .610).
- Prediction loss .183 over steps 1–50, against .179 at the end of the first block, then .195, .203 and .187. So a
  start that carries everything shows no bump. The main loss shows none either (.471 after .455).

**Run:ai moved job b once (for gate G3; read 18 Dec 12:44 from the pod events).** At 10:09:24 `burden-s259-b` was
"preempted and rescheduled due to bin packing", from dgxa100-c to dgxa100-b (both A100 nodes). Seeds 11–15 were about
25 minutes into their first block; it started again from stage 250's models at 10:09:36, as the chain is built to do.
Job a has not been moved.

**Look 1: the trainer's own evaluations (18 Dec 12:46; described; not the rule's reading; no block finished yet).**

Burden here is the trainer's linear R² of lesion volume from the code, test subjects, mean of T1 and FLAIR. At 20,000
steps it went with the rule's reading of burden's own part only loosely: the six codes at .56–.72 had own parts from
−.05 to .43, the four at .84–.90 had .59–.68. So a value near .6 says little, and .8 or more has so far come with
burden's own part.

| seed | at 20,000 steps (rule's reading) | steps now | burden at 20,000 | now | change |
|---|---|---|---|---|---|
| 6 | not complete | 34,000 | .598 | .628 | +.030 |
| 7 | complete | 36,000 | .836 | .909 | +.073 |
| 8 | complete | 36,000 | .904 | .936 | +.032 |
| 9 | not complete | 38,000 | .569 | .601 | +.032 |
| 10 | complete | 36,000 | .904 | .931 | +.028 |
| 11 | not complete | 32,000 | .670 | .700 | +.030 |
| 12 | not complete | 30,000 | .608 | .576 | −.033 |
| 13 | not complete | 30,000 | .719 | .789 | +.070 |
| 14 | complete | 32,000 | .870 | .903 | +.033 |
| 15 | not complete | 30,000 | .556 | .841 | +.285 |

- Of the six codes not complete at 20,000 steps, two have clearly moved: seed 15 (past .75 at 28,000 steps) and seed
  13 (past .75 at 24,000). Four have not: seeds 6, 9 and 11 are up by .03, seed 12 is down by .03. Yardstick: the four
  complete codes' value moves by .009 on average between two evaluations (largest .024).
- The four complete codes went on rising slowly (+.03 to +.07).
- The six other factors, each code's lowest value in its lower view: none fell by more than .04, except seed 13's
  left–right value (.64 to .53) while its burden value rose. Earlier longer-training runs had a gap that moved
  between burden and left–right (finding 4), so seed 13 is one to watch in the first interim scoring.
- This is 10,000–18,000 steps into the stage, of 180,000. In stage 250 a code's burden value rose within a few
  thousand steps, at a different time per seed (10,000–18,000 steps for the four complete ones), so no rise yet says
  little about later.

(No result yet. The first interim scoring comes when all ten seeds have finished their first block, about 15:15.)
