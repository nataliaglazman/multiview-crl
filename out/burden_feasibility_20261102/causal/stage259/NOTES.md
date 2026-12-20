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
  seeds 11–15). A100s only, the reference's GPU type. (From 19 Dec 01:06 the blocks run on CREATE, all ten seeds in
  one A100 job: see the change of that date.)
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
- `interim.sh` (added 18 Dec 12:46, one end per call from 16:43): one pass per block end. Copies the finished blocks
  back, compares each copied model with the cluster's checksum, runs `score.sh` on that end into `interim/toEEEk/`,
  and joins the ends scored so far (`interim_join.py`) into `interim/summary.txt`. Described only.
- `test_summary.py`, `test_job.py`, `tests.log`: 17 unit tests.
- `cluster.env` (19 Dec): where the run is. `wait.sh`, `interim.sh` and `progress.sh` read it (CREATE now; Run:ai's
  values are in its comment).
- `create/` (19 Dec, the move to CREATE): `copy_bank.sh` (the bank, through the PC, with checksums), `job_create.sh`
  (`job.sh` plus a stop file and a time guard), `preflight.sh` (the speed and evaluation test), `create_job.sbatch`
  (the SLURM job: GPU test, preflight, a gate that waits for the hand-over, the chains), `handover.sh` (suspends the
  Run:ai jobs, copies their finished blocks, opens the gate), `create_follow.sbatch` (goes on after the first job's
  48 hours), `patch_watchers.py` (the change to the three scripts above).
- `a.json`, `a.txt`, `detect.json`, `detect.txt`, `summary.txt` (20 Dec 09:34): the final scoring of all 110 codes
  (the reference's ten, stage 250's ten and the 90 block ends), with the gates and rule R259.
- `describe.py`, `describe.txt` (20 Dec, after the reading): stage 250's described checks on this stage's codes.
- `final_figure.py`, `final.png`, `final.csv` (20 Dec, after the reading): one figure of the final scoring. It
  re-scores nothing.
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
- **18 Dec 16:43, after the first interim scoring: `interim.sh` scores one block end per call.** Reason: the first
  pass took 72 minutes for 30 codes on the loaded PC (the linear call 44, the kernel call 20), and scoring every end
  again at each pass would grow to 100 codes. Each call still holds the 20 baseline codes, so gate G4 is checked
  every time. `interim_join.py` joins the calls and refuses if a code reads differently in two of them. A code's
  reading does not depend on the other codes in its call: the 20 baseline codes read the same to the last digit in
  stage 250's 20-code call and in this 30-code call (200 kernel and 380 linear numbers, largest difference 0). The
  joined files give the first pass's summary back, letter for letter. `score.sh` and `summary.py` are unchanged, and
  the reading at 200,000 steps is still one call on all nine blocks.
- **19 Dec 01:06, after the interim scoring at 40,000 steps and before any later one: the run moved from Run:ai to
  CREATE** (the user, 19 Dec about 00:14: "can you run the synthetic dataset on the create cluster instead"). CREATE is
  KCL's computing cluster. Its jobs wait in a queue (SLURM), run for up to 48 hours and are not evicted. Why it helps:
  Run:ai stopped the two jobs nine times in 15 hours (see "Readings"), and 16 of 90 blocks were done. No reading led
  to the move. The only scoring seen was the interim one at 40,000 steps, and rule R259 is unread.
  - **Unchanged:** the recipe's flags, the seeds, the nine blocks and their names, the carried state, the wrapper, the
    trainer copy (`warm.py`, same sha256), the bank (88 files, same sha256 on both clusters), the tracked code (the
    Run:ai checkout's commit 3b83c41; 130 code files compared by sha256), and all scoring, which is on the PC.
  - **The GPU.** CREATE's is `NVIDIA A100 80GB PCIe` (node arc-hpc-vm064). Run:ai's were A100-SXM4-40GB. Gate G3 says
    A100s only, and that holds. All ten seeds now share that one GPU: only one working A100 was free. Ten trainers
    side by side take .61 s a step each (five: .38 s), so a block takes longer. Nothing else follows from sharing.
  - **The software.** CREATE's environment `multiview-env` has Python 3.10.20, scikit-learn 1.7.2 and SciPy 1.15.3.
    Run:ai's image has 3.12.13, 1.9.0 and 1.17.1. PyTorch (2.3.1+cu121) and NumPy (1.26.4) are the same.
  - **Checked before the hand-over** (a preflight inside the CREATE job: the real bank, trainer copy and flags, 200
    steps). A model trained on Run:ai is evaluated on CREATE as on Run:ai. For stage 250's models of seeds 11–15 the
    21 measures differ by a median of 2e-9 to 4e-9 (largest 3e-5). Gate G1 allows 1e-4.
  - **The job script.** `create/job_create.sh` is `job.sh` plus 16 lines. Before it starts a block that is not
    finished, it stops if a stop file is there, or if fewer than 7 hours of the job's 48 are left (so the time limit
    cuts no block). `job.sh`'s four chain tests pass on it, and four more test the two additions.
  - **Gate G3 on CREATE** is read from the scheduler's record (`logs/create_sacct.txt`) and from each job's own output
    (`logs/stage259_create_JOB.out`: node and GPU).
  - **What the move cannot do.** A block trained on another machine is not the same to the last digit. That was so
    on Run:ai too, where blocks restarted on three nodes, and the rule never needed it. Seeds 11, 12, 13 and 15 have
    blocks 2–9 on CREATE and the other six have blocks 3–9, so nothing the rule reads compares the two clusters.
  - **The watcher and the looks** follow the run through `cluster.env`. On CREATE the watcher ends when no job named
    `s259-c` runs or waits (two polls in a row), not on the 600-minute quiet rule. Tested on four stand-in cases
    (a job runs; none is left; the queue cannot be read; a traceback) and on one real poll.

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

**Interim scoring 1: the block to 40,000 steps (scored 18 Dec 14:57–16:09; described; rule R259 is not read).**

All ten first blocks finished by 14:57; the ten copied models match the cluster's checksums. Gates on this part: G1
and G2 pass for block 1 of all ten seeds, and G4 passes (the reference re-reads 6 complete and 5 holding, stage 250's
codes 4 and 3). Output: `interim/summary_to040k.txt`.

| | 20,000 steps | 40,000 steps |
|---|---|---|
| complete (non-linear; the reading that decides at 200,000) | 4 of 10: s7, s8, s10, s14 | 6 of 10: s6, s7, s8, s10, s14, s15 |
| holds (linear; described) | 3 of 10: s8, s10, s14 | 5 of 10: s7, s8, s10, s14, s15 |

The kernel reading's two numbers per code, T1 / FLAIR (complete needs both at .40 or more in both views):

| seed | last own-part direction, 20,000 | 40,000 | ventricle–burden worst direction, 20,000 | 40,000 |
|---|---|---|---|---|
| 6 | −.05 / −.04 | .65 / .67 | −.04 / −.03 | .65 / .67 |
| 15 | .08 / .13 | .73 / .75 | .12 / .15 | .74 / .75 |
| 9 | .03 / .05 | .03 / .05 | .19 / .23 | .31 / .34 |
| 11 | .08 / .12 | .09 / .11 | .41 / .41 | .45 / .45 |
| 12 | −.07 / −.06 | −.04 / −.06 | −.06 / −.05 | −.03 / −.04 |
| 13 | .25 / .23 | .22 / .25 | .36 / .34 | .38 / .39 |
| 7 | .59 / .56 | .73 / .73 | .59 / .57 | .73 / .73 |
| 8 | .66 / .68 | .75 / .77 | .67 / .68 | .76 / .77 |
| 10 | .64 / .63 | .72 / .74 | .65 / .64 | .72 / .74 |
| 14 | .63 / .66 | .75 / .76 | .64 / .67 | .76 / .76 |

- Two codes became complete (seeds 6 and 15) and none was lost. The four that were complete read higher (.56–.68 to
  .72–.77).
- Four codes have not moved on the first number: seeds 9, 11, 12 and 13.
- The trainer's burden value did not foretell this. Seed 6 became complete at a trainer's value of only .67. Seed 13
  passed .75 on the trainer's value at 24,000 steps and is not complete (it is back at .75 by 46,000 steps). So
  look 1's ".8 or more has so far come with burden's own part" holds, and its reverse does not.
- The first block's start, described (plain explanation 3): the prediction loss over the first 50 steps was 1.39
  times the last value of stage 250's run in the median seed (largest 1.53): the known short bump of the fresh
  optimiser. No code first passed .75 on the trainer's value within 2,000 steps of the start.
- Evaluations rose by .0007 over the block's last 2,000 steps (stage 250 at 20,000 steps: .014).
- Memorising: top-1 on training minus test subjects −.000 (20,000 steps: −.003).
- What this is not: the rule's reading. Six of ten is also what the reference had (6 of 10 on 2,000 subjects), and the
  rule's cuts are 8 and 9 at 200,000 steps.

**Run:ai stopped the two jobs nine times in 15 hours (for gate G3; read 19 Dec 00:16 and 01:14 from the pod events,
saved as `logs/runai_describe_*.txt` and `logs/describe_{a,b}.txt`).** This replaces "moved job b once" above.

| job | stopped (18 Dec) | reason the scheduler gave | started again | node |
|---|---|---|---|---|
| a | 18:30:55 | bin packing (the scheduler packs jobs onto fewer nodes) | 18:31:31 | dgxa100-c to -b |
| a | 21:22:23 | preempted by another project's workload | 21:34:00 | to -d |
| a | 21:53:22 | preempted by another project's workload | 22:06:00 | to -b |
| a | 22:06:05 | none (5 s after it started) | 22:24:14 | -b |
| b | 10:09:24 | bin packing | 10:09:35 | dgxa100-c to -b |
| b | 18:30:55 | bin packing | 18:31:31 | to -d |
| b | 19:40:13 | bin packing | 19:40:56 | to -b |
| b | 21:18:27 | preempted by another project's workload | 22:06:00 | -b |
| b | 22:06:06 | none (6 s after it started) | 22:27:43 | -b |

- All three nodes are A100 nodes. Each time the five unfinished blocks started again from their first step.
- The scheduler's message at the preemptions: the project used 20 GPUs, with a quota of 1 and a fair share of 14–15
  (stage 259's two jobs and 18 jobs of stages 265 and 266).
- The cost: 16 of 90 blocks in 15 h 21 min. Undisturbed, each seed would have finished three or four blocks (a block
  took 3.3–4.1 hours), 30 to 40 in all.

**The move to CREATE (19 Dec 00:19–01:17; checks of the tools, not a result).**

- **Access and space.** A login from the PC needs the user's approval at CREATE's portal (given about 00:18). One
  connection is kept open and reused. The user's scratch folder had 62 GB free of 200; the stage's tree takes 46 GB
  (`/scratch/users/k24058220/crl-2/multiview-crl`, laid out as the Run:ai checkout, so every path and run argument is
  the same). The older checkout in the home folder there is another version and was not touched.
- **One GPU there is faulty.** On node arc-hpc-comp202 the free A100 is listed by `nvidia-smi`, but PyTorch says "No
  CUDA GPUs are available" (two probe jobs). Every job leaves that node out. Node arc-hpc-vm064 works (a third probe).
- **Copies, each compared by sha256 on both sides:** the code (130 files), the bank (88 files, 43 GB in 9 min 25 s
  through the PC), stage 250's ten runs and logs.
- **The job.** Job 39386046 asked for 30 cores and could not be placed (that node keeps one of its 30 for the system);
  it was cancelled and ran nothing. Job 39386072 (28 cores, 128 GB, 48 hours) started at 00:41:49 on arc-hpc-vm064.
- **Preflight** (names `speedN_sSEED`, not part of the chain; 15 short runs, all ended DONE). Five trainers side by
  side: .36–.41 s a step over steps 101–200 (Run:ai: .40). Ten: .59–.66 s. The evaluation check is in the change
  entry above.
- **Hand-over** (`create/handover.sh`, log `logs/create_handover.log`). 01:05:21: both Run:ai jobs suspended; by
  01:05:49 both said Stopped, with no pod. 01:06:10: 16 finished blocks listed (per seed 2 2 2 2 2 1 1 1 2 1). 01:06:15:
  their 64 files were on CREATE with equal sha256. 01:06:16: the CREATE job began the ten chains.
- **Lost at the hand-over:** the ten blocks that were running. At 01:00 they were at steps 9,500–12,800 of 20,000.
  They started again on CREATE from their first step.
- **The ten starts on CREATE.** Every log says "carried from …: prediction maps, whitening, momentum copy, optimiser
  at step [20000]" (or [40000]). Each first evaluation repeats the last one of the block before, trained on Run:ai:
  median difference 7e-10 to 4e-9 over the 21 measures, largest 1e-5 (gate G1 allows 1e-4). Settings as designed:
  seed s + 1000 b, the carry option on, 20,000 steps, evaluations every 2,000. At 01:17 the GPU was fully used
  (100%, 32 of 80 GB), with .60 s a step.
- **The Run:ai jobs are suspended, not deleted.** `runai training standard resume burden-s259-a --project nglazman`
  would start one again from its own 16 blocks. Do not resume them while CREATE runs: the same blocks would be
  trained twice.
- **After 48 hours.** Job 39386215 (`create/create_follow.sbatch`) waits for job 39386072 to end and goes on from the
  last finished blocks. It ends at once if another stage 259 job is running.
- **Time (an estimate).** Ten side by side should take 6 to 6.5 hours a block (Run:ai's blocks took 3.3–4.1 hours at
  .40 s a step; at step 500 the ten were at 1.34–1.39 s a step with the first rebuild counted in, 1.47 times
  Run:ai's .92 with five). Six seeds need 7 more blocks and four need 8. So 45 to 50 hours: late on 20 Dec or early
  on 21 Dec, with the last block of four seeds in the follow-up job. A second working A100 on CREATE would shorten
  this; five seeds can move to one at a block end (the stop files). (This estimate was too slow: see "The run's
  speed on CREATE" below.)
- **Watching.** `wait.sh` runs again since 01:13 (`wait.pid`; one poll every 10 minutes, now of CREATE), and so does
  `LOOP=1 interim.sh`. If the kept connection is lost and CREATE asks for a new approval, the polls fail and are
  skipped until someone logs in from the PC once (`ssh create`). At 01:07 a new login still worked without one.

**The run's speed on CREATE (read 19 Dec 09:56; it replaces the estimate above).**

- The first two rounds of ten blocks took 4 h 02 min to 4 h 28 min a block (started 01:06; ended 05:09–05:34, then
  09:19–09:42), at .73 s a step over a whole block. That is what Run:ai's blocks took with five trainers on a GPU.
- The estimate of 6 to 6.5 hours was wrong. It used the ratio of the first 500 steps, which hold the start-up and the
  first rebuild of the neighbourhoods; after that ten trainers on this GPU keep Run:ai's pace.
- At 09:45: 36 of 90 blocks (per seed 4 4 4 4 4 3 3 3 4 3), no traceback, no failed block, one job start.
- At this pace the six seeds with five blocks left end about 06:30 on 20 Dec and the four with six left about 10:30,
  inside the first job's 48 hours (it ends at 00:41 on 21 Dec). The follow-up job would then find nothing to do.
- Moving five seeds to a second A100 would now save little. It is not planned.

**Interim scorings 2 and 3: the blocks to 60,000 and 80,000 steps (scored 19 Dec 05:34–05:45 and 09:45–09:55;
described; rule R259 is not read).**

All ten seeds had finished the block to 60,000 steps by 05:33 and the block to 80,000 by 09:43. Each time the ten
copied models matched the cluster's checksums. Gates on this part: G1 and G2 pass for every block scored (30 blocks;
every first evaluation on CREATE repeats the block before, largest difference 1.1e-5), and G4 passes in both calls. Output:
`interim/summary_to060k.txt`, `interim/summary_to080k.txt`.

| | 20,000 | 40,000 | 60,000 | 80,000 steps |
|---|---|---|---|---|
| complete (non-linear; decides at 200,000) | 4 of 10 | 6 of 10 | 6 of 10 | 6 of 10: s6, s7, s8, s10, s14, s15 |
| holds (linear; described) | 3 of 10 | 5 of 10 | 5 of 10 | 4 of 10: s7, s8, s10, s15 |

The kernel reading's last own-part direction, T1 / FLAIR (complete needs .40 in both views on this number and on the
ventricle–burden worst direction):

| seed | 20,000 | 40,000 | 60,000 | 80,000 |
|---|---|---|---|---|
| 6 | −.05 / −.04 | .65 / .67 | .73 / .76 | .73 / .76 |
| 15 | .08 / .13 | .73 / .75 | .76 / .77 | .78 / .79 |
| 9 | .03 / .05 | .03 / .05 | .02 / .04 | .02 / .03 |
| 11 | .08 / .12 | .09 / .11 | .08 / .09 | .07 / .07 |
| 12 | −.07 / −.06 | −.04 / −.06 | −.05 / −.05 | −.10 / −.10 |
| 13 | .25 / .23 | .22 / .25 | .29 / .27 | .26 / .26 |
| 7 | .59 / .56 | .73 / .73 | .77 / .77 | .75 / .76 |
| 8 | .66 / .68 | .75 / .77 | .76 / .78 | .78 / .80 |
| 10 | .64 / .63 | .72 / .74 | .73 / .75 | .75 / .78 |
| 14 | .63 / .66 | .75 / .76 | .74 / .77 | .77 / .78 |

- The same six codes are complete at 40,000, 60,000 and 80,000 steps. None was gained or lost after 40,000.
- Seeds 9, 11, 12 and 13 have not moved on the number that fails them: .02 to .26 at 80,000 steps, where they read
  −.07 to .25 at 20,000.
- Their other number, the ventricle–burden worst direction: seed 13's rose (.36 / .34 at 20,000 steps to .48 / .51),
  seed 11's is at the line (.41 / .41 to .40 / .36), seed 9's is .32 / .33, seed 12's −.10 / −.09.
- The linear reading fell between 60,000 and 80,000 steps in three complete codes, while their kernel reading stayed.
  Last own-part direction: seed 14 .62 / .65 to .42 / .39 (it no longer holds), seed 7 .63 / .62 to .48 / .47, seed 10
  .70 / .69 to .64 / .63.
- The carried starts are seamless on both clusters. Prediction loss over a block's first 50 steps, as a multiple of
  the last value of the block before: 1.00 in the median seed for block 2 (largest 1.05), 1.02 for block 3 (largest
  1.09). The first block, with its fresh optimiser, had 1.39.
- Evaluations over the last 2,000 steps: −.004 at 60,000 and −.006 at 80,000 (stage 250 at 20,000 steps: +.014).
  Memorising: −.006 and −.004.
- What this is not: the rule's reading. The rule's cut of 8 needs two more complete codes at 200,000 steps.

**Interim scoring 4: the block to 100,000 steps (scored 19 Dec 13:47–13:57; described; rule R259 is not read).**

All ten seeds had finished the block to 100,000 steps by 13:47 (46 of 90 blocks by 13:50; a block still takes 4 h 05
min to 4 h 28 min; no traceback, no failed block, one job start). The ten copied models match the cluster's
checksums. G1 and G2 pass for the 40 blocks scored, and G4 passes. Output: `interim/summary_to100k.txt`.

| | 60,000 | 80,000 | 100,000 steps |
|---|---|---|---|
| complete (non-linear; decides at 200,000) | 6 of 10 | 6 of 10 | 6 of 10: s6, s7, s8, s10, s14, s15 |
| holds (linear; described) | 5 of 10 | 4 of 10 | 2 of 10: s8, s15 |

Last own-part direction, T1 / FLAIR, in both readings (.40 is the line):

| seed | kernel, 60,000 | 80,000 | 100,000 | linear, 60,000 | 80,000 | 100,000 |
|---|---|---|---|---|---|---|
| 6 | .73 / .76 | .73 / .76 | .71 / .69 | .24 / .24 | .22 / .21 | .12 / .16 |
| 15 | .76 / .77 | .78 / .79 | .78 / .79 | .65 / .68 | .64 / .67 | .61 / .61 |
| 7 | .77 / .77 | .75 / .76 | .76 / .78 | .63 / .62 | .48 / .47 | .40 / .39 |
| 8 | .76 / .78 | .78 / .80 | .80 / .81 | .69 / .70 | .67 / .68 | .53 / .52 |
| 10 | .73 / .75 | .75 / .78 | .76 / .79 | .70 / .69 | .64 / .63 | .39 / .45 |
| 14 | .74 / .77 | .77 / .78 | .76 / .80 | .62 / .65 | .42 / .39 | .27 / .28 |
| 9 | .02 / .04 | .02 / .03 | .01 / .02 | −.01 / −.01 | −.00 / −.00 | −.01 / −.01 |
| 11 | .08 / .09 | .07 / .07 | −.03 / −.02 | −.02 / −.02 | −.01 / −.01 | −.01 / −.02 |
| 12 | −.05 / −.05 | −.10 / −.10 | −.11 / −.13 | −.03 / −.02 | −.03 / −.02 | −.02 / −.02 |
| 13 | .29 / .27 | .26 / .26 | .38 / .43 | .02 / −.00 | .00 / .01 | .00 / −.01 |

- The same six codes are complete, as at 40,000, 60,000 and 80,000 steps. Their kernel reading is .69 to .81.
- Seed 13 is near the line for the first time: .38 / .43 on the last own-part direction (T1 is just under .40), and
  .61 / .64 on the ventricle–burden worst direction (.48 / .51 at 80,000).
- Seeds 9, 11 and 12 have not moved (seed 11 fell to −.03 / −.02, and its worst direction to .32 / .31).
- The linear reading of the six complete codes falls from 60,000 steps on, in every one of them, while their kernel
  reading stays. Seeds 7 and 10 no longer hold (.40 / .39 and .39 / .45), nor does seed 14 (.27 / .28). So burden's
  own part stays in these codes and becomes less linear.
- Carried starts, block 4: prediction loss over the first 50 steps .96 times the last value of the block before in
  the median seed (largest 1.09). Evaluations over the last 2,000 steps: −.009. Memorising: −.002.
- What this is not: the rule's reading. The linear count gets the same cut as the non-linear one, and the non-linear
  one decides.

**Interim scoring 5: the block to 120,000 steps (scored 19 Dec 17:58–20:41; described; rule R259 is not read).**

All ten seeds had finished the block to 120,000 steps by 17:58 (56 of 90 blocks; this round took 4 h 03 min to 4 h 17
min a block; no traceback, no failed block, one job start). The ten copied models match the cluster's checksums. G1
and G2 pass for the 50 blocks scored, and G4 passes. Output: `interim/summary_to120k.txt`. The scoring took 2 h 43
min, not 11: the PC was busy with another session's work (load 16–19 on 16 cores), and the tools run at low priority.

| | 80,000 | 100,000 | 120,000 steps |
|---|---|---|---|
| complete (non-linear; decides at 200,000) | 6 of 10 | 6 of 10 | 7 of 10: s6, s7, s8, s10, s13, s14, s15 |
| holds (linear; described) | 4 of 10 | 2 of 10 | 1 of 10: s15 |

Last own-part direction, T1 / FLAIR, in both readings (.40 is the line):

| seed | kernel, 80,000 | 100,000 | 120,000 | linear, 80,000 | 100,000 | 120,000 |
|---|---|---|---|---|---|---|
| 13 | .26 / .26 | .38 / .43 | .71 / .72 | .00 / .01 | .00 / −.01 | .01 / .02 |
| 6 | .73 / .76 | .71 / .69 | .72 / .74 | .22 / .21 | .12 / .16 | .15 / .12 |
| 15 | .78 / .79 | .78 / .79 | .76 / .78 | .64 / .67 | .61 / .61 | .49 / .47 |
| 7 | .75 / .76 | .76 / .78 | .73 / .76 | .48 / .47 | .40 / .39 | .22 / .23 |
| 8 | .78 / .80 | .80 / .81 | .77 / .80 | .67 / .68 | .53 / .52 | .29 / .34 |
| 10 | .75 / .78 | .76 / .79 | .75 / .77 | .64 / .63 | .39 / .45 | .24 / .27 |
| 14 | .77 / .78 | .76 / .80 | .77 / .80 | .42 / .39 | .27 / .28 | .08 / .09 |
| 9 | .02 / .03 | .01 / .02 | −.01 / −.00 | −.00 / −.00 | −.01 / −.01 | −.01 / −.01 |
| 11 | .07 / .07 | −.03 / −.02 | −.05 / −.05 | −.01 / −.01 | −.01 / −.02 | −.02 / −.01 |
| 12 | −.10 / −.10 | −.11 / −.13 | −.13 / −.14 | −.03 / −.02 | −.02 / −.02 | −.02 / −.02 |

- Seed 13 became complete: .71 / .72 on the last own-part direction and .74 / .75 on the ventricle–burden worst
  direction. It never read linearly (.01 / .02). The six others stay complete (.72 to .80).
- Seeds 9, 11 and 12 have not moved: −.14 to −.00. Their worst direction is .28 / .27, .29 / .29 and −.12 / −.13.
- The linear reading keeps falling in the complete codes. Only seed 15 still holds (.49 / .47).
- The trainer's own evaluations say the same of every factor. They are linear readouts from the 8-unit code on the
  test subjects; mean of the ten seeds and both views at the block ends 40,000, 60,000, 80,000, 100,000, 120,000:
  lesion volume .79, .79, .74, .69, .67; brain .94 to .83; ventricle .93 to .83; thickness .93 to .78; temporal .95
  to .68; left–right .89 to .69; sulcal .82 to .73. Lesion volume read from the pooled features that feed the code
  stays at .92–.94, and the two views' codes agree as before (r .99).
- So from 60,000 steps on the code becomes less linear. For burden's parts the kernel reading stays. For the other
  factors only these linear readings were looked at here.
- Carried starts, block 5: .98 times the last value of the block before in the median seed (largest 1.03).
  Evaluations over the last 2,000 steps: −.010. Memorising: +.004.
- What this is not: the rule's reading. At 200,000 steps the rule calls 7 or fewer "C4 stands" and 8 "unresolved".

**Interim scorings 6 and 7: the blocks to 140,000 and 160,000 steps (scored 19 Dec 22:12–23:58 and 20 Dec
02:38–02:48; described; rule R259 is not read).**

- 140,000 steps: complete 7 of 10 and holds 1 of 10 (s15), the same codes as at 120,000.
- 160,000 steps: complete 7 of 10, the same seven. Holds 0 of 10: s15's linear last own-part direction fell to
  .38 / .41.
- The loop stopped there to report the change and was not started again. So the end at 180,000 steps was scored only
  in the final scoring (complete 7, holds 1: s8, at .46 / .48).
- The ten copied models matched the cluster's checksums each time. Output: `interim/summary_to140k.txt`,
  `interim/summary_to160k.txt`.

**The run's end (20 Dec 09:04) and the copies.**

- All 90 blocks ended in DONE: 16 on Run:ai (18 Dec 09:44 to 19 Dec 01:05) and 74 on CREATE (19 Dec 01:06 to 20 Dec
  09:04, 31 h 58 min). No traceback and no failed block.
- On CREATE a block took 3.9 to 4.5 hours while ten trainers shared the A100 (70 blocks, median about 4.15 h). The
  last block of seeds 11, 12, 13 and 15 ran four side by side and took 2.6 hours. The run ended an hour and a half
  before the estimate of 19 Dec.
- Job 39386072 ended by itself after 32 h 22 min (COMPLETED, one start). The follow-up job 39386215 started at
  09:34:52, found every block done and ended 7 seconds later. It trained nothing.
- The watcher saw 90 of 90 at 09:06, copied the blocks back and ran `score.sh` from 09:06 to 09:34 (28 minutes; the
  PC was free).
- Compared at 09:39: the 90 models, 90 reports and 90 block logs on the PC have CREATE's sha256 (270 files). So the
  follow-up job changed none of them.
- The Run:ai job logs on the PC equal Run:ai's own (sha256, 09:41). Run:ai's login had expired by then, so the state
  of the two suspended jobs was not read again (last read 19 Dec 01:14: stopped, no pods).

**Gates (read 20 Dec 09:34–09:41). All four pass.**

- **G1.** 90 of 90 block logs end in DONE. Every block's first evaluation repeats the last one of the block before:
  exactly in 80 blocks, and to within 1.1e-5 (medians at most 3.9e-9) in the ten blocks that were the first on CREATE.
- **G2.** Each block's settings equal stage 250's but for the output folder, the seed, the starting model and the carry
  option.
- **G3.** A100s only. Run:ai: A100-SXM4-40GB on nodes dgxa100-b, -c and -d; job a started 5 times and job b 6 times
  (the nine stops listed above). CREATE: one NVIDIA A100 80GB PCIe on arc-hpc-vm064, one start
  (`logs/create_sacct.txt`, `logs/stage259_create_39386072.out`). Every move re-ran its unfinished blocks from their
  first step: the nine on Run:ai, and the hand-over to CREATE.
- **G4.** Scored again in the same calls, the reference reads 6 complete and 5 holding, and stage 250's codes 4 and 3.
  The final scoring also repeats the seven interim scorings exactly (90 codes, largest difference 0).

**The reading (20 Dec 09:34, once): rule R259 says C4 stands, with both controls (draft A).**

- K = 7 of the ten codes are complete at 200,000 steps: s6, s7, s8, s10, s13, s14, s15. The rule asks for 9 or 10 to
  reword C4 and calls 8 unresolved.
- L = 0 of 10 hold linearly. The same cut gives the same reading, so the two readings agree.
- The expectation written beforehand was 6 to 8, most likely 7.

| steps (thousands) | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| complete (non-linear; decides at 200) | 4 | 6 | 6 | 6 | 6 | 7 | 7 | 7 | 7 | 7 |
| holds (linear; described) | 3 | 5 | 5 | 4 | 2 | 1 | 1 | 0 | 1 | 0 |

At 200,000 steps, T1 / FLAIR (.40 is the line). "Last" is the last own-part direction and "worst" the ventricle–burden
worst direction. "Lowest" is the smallest of the non-linear readout's four values, at 120,000 and at 200,000 steps.
The last column is the same seed's verdict in the reference (2,000 subjects, 20,000 steps).

| seed | non-linear, last | non-linear, worst | linear, last | linear, worst | lowest | at 200,000 | reference |
|---|---|---|---|---|---|---|---|
| 6 | .59 / .60 | .70 / .73 | .04 / .04 | .27 / .27 | .72, .59 | complete | complete |
| 7 | .61 / .61 | .68 / .68 | .09 / .14 | .31 / .29 | .73, .61 | complete | not complete |
| 8 | .66 / .67 | .79 / .81 | .32 / .37 | .56 / .54 | .77, .66 | complete | not complete |
| 10 | .57 / .62 | .76 / .78 | .18 / .22 | .56 / .59 | .75, .57 | complete | complete |
| 13 | .77 / .79 | .78 / .80 | .13 / .13 | .72 / .72 | .71, .77 | complete | complete |
| 14 | .72 / .74 | .72 / .75 | .27 / .28 | .46 / .47 | .77, .72 | complete | not complete |
| 15 | .54 / .58 | .59 / .63 | .01 / .03 | .36 / .42 | .76, .54 | complete | complete |
| 9 | −.07 / −.06 | .18 / .22 | −.01 / −.01 | .17 / .19 | −.01, −.07 | not complete | not complete |
| 11 | −.11 / −.09 | .20 / .21 | −.02 / −.02 | .20 / .23 | −.05, −.11 | not complete | complete |
| 12 | −.13 / −.14 | −.12 / −.13 | −.02 / −.02 | −.01 / −.01 | −.14, −.14 | not complete | complete |

**Described at 200,000 steps (decides nothing).** Output: `summary.txt`, `describe.txt` (from `describe.py`, written
after the reading), and the figure `final.png` with its twin `final.csv`.

- **Settled?** K at 160,000, 180,000 and 200,000 steps: 7, 7, 7, the same seven codes since 120,000. The trainer's
  evaluations fell over the last 2,000 steps (−.018; stage 250 at its end +.014, the reference +.003).
- **Paired by seed, against 20,000 steps.** Gained: s6 and s15 in the block to 40,000, s13 in the block to 120,000.
  Lost: none. No complete code became incomplete at any block end.
- **Against the reference** (the same seeds on 2,000 subjects). Gained s7, s8, s14; lost s11, s12; s9 fails in both.
  7 against 6 is no difference (Fisher p = 1.00).
- **What the three failures lack: burden's own part,** as in stage 250. Non-linear R², T1 / FLAIR, at 20,000 and at
  200,000 steps: s9 .20 / .23 and .19 / .23; s11 .43 / .42 and .22 / .22; s12 −.05 / −.03 and −.12 / −.13. Ten times
  the training moved none of them towards the line.
- **The codes are past their best.** The seven keep burden's own part (.60 to .82 at 200,000 steps; mean .77 at
  120,000 and .73 at 200,000). But from about 140,000 steps other factors' own parts wear down, in the non-linear
  readout too. At 120,000 and at 200,000 steps: temporal in s6 (.76 / .79, .62 / .62) and s10 (.84 / .86, .65 / .69),
  left–right in s8 (.97 / .97, .68 / .70) and s15 (.94 / .94, .72 / .75), brain in s7 (.99 / .99, .79 / .79). The
  lowest of the rule's four values fell in six of the seven (table above). All seven are still .14 or more above
  the line.
- **Linear readability goes first.** The trainer's own linear readouts from the code, mean of the ten seeds and both
  views, at 20,000, 60,000, 120,000 and 200,000 steps: lesion volume .72, .79, .67, .57; brain .94, .94, .83, .68;
  ventricle .92, .92, .83, .69; thickness .92, .92, .78, .71; temporal .93, .90, .68, .60; left–right .89, .88, .69,
  .64; sulcal .75, .79, .73, .74. The three failures end lower (lesion volume .27, brain .41). The pooled features
  that feed the code read lesion volume at .93 to .94 from 40,000 steps on, and the two views' codes agree (r .99).
  No code holds linearly at 200,000 steps, against 5 of 10 in the reference (Fisher p = .03).
- **Plain explanations.**
  1. Chance. 7 of 10 has an exact 95% interval of .35 to .93. A true rate of .9 gives 7 or fewer in 7.0% of cases,
     .8 in 32% and .7 in 62%. So this count alone does not exclude a rate of .9 at the 5% level, as stage 250's 4 of
     10 did (.015%). The rule's cut was set beforehand from C4's own use: 7 of 10 counts as not reliable there, and
     reliable is 15 of 15.
  2. Longer training alone. Against 20,000 steps the same ten runs gained three codes; that is the training length.
     Against the reference the count is 7 against 6, which the rules said would not be seen as a rise. The
     separating arm stays unrun: the rules say that at K ≤ 7 nothing more is trained.
  3. The restarts. Blocks 2 to 9 start with the prediction loss at .96 to 1.03 times the last value of the block
     before (median of ten seeds; largest 1.13). Block 1, which starts the optimiser and the momentum copy afresh:
     1.39. The trainer's evaluations change by +.003 over a block's first 2,000 steps (SD .037, n 90) and by −.003
     over its other intervals (SD .033, n 810). None of the three codes that first read burden at .75 in this stage
     did so in a block's first 2,000 steps. The learning rate is constant, so no schedule restarts with a block. No
     sign that the restarts matter.
  4. Closer neighbours. Still not separated from the subject count.
  5. Memorising. Training minus test subjects in finding the other view: −.006 to +.004 at every block end, +.003 at
     200,000 steps (the reference +.073). With 320 passes over 20,000 subjects the codes do not memorise.
- **Limits.** One bank, one larger size, one width, ten seeds, one length. The chain is blocks, not one unbroken run,
  on two clusters (16 blocks on A100 40GB, 74 on an A100 80GB that ten trainers shared). The readings were falling
  at the last step, so a longer run may lose codes. Nothing here is about ADNI scans.

**Draft A with its numbers** (`paper/CLAIMS.md` is not edited by this stage; the wording is the one written before
the run):

- Claim: "No change to training makes the matched width reliable. Neither does ten times the training subjects, at
  the recipe's length or with every subject seen as often as before."
- Added evidence: "On 20,000 training subjects in place of 2,000, 4 of 10 are complete at 20,000 steps and 7 of 10
  at 200,000 (linear 3 and 0 of 10), against 6 of 10 (5 of 10) at the same seeds and GPU type (stages 250, 259)."
- Status: "FROZEN. One bank, 5–10 seeds per variant; one larger training set; the longer run was trained in blocks of
  20,000 steps that carry their state over."
- Two things the draft could not know, for whoever edits the claim (written after the result):
  - "GPU type" holds as "A100": 74 of the 90 blocks ran on another cluster's A100 80GB.
  - 7 of 10 on its own leaves a rate of .9 possible (7.0%). The claim rests on the rule's cut, on the three failures
    that did not move in 180,000 more steps, and on stage 250's 4 of 10.

**What follows.** By the rules, at K ≤ 7 nothing more is trained. Open, each for the user: deleting the two suspended
Run:ai jobs (`burden-s259-a`, `-b`); clearing the stage's tree on CREATE's scratch (47 GB of a 200 GB quota; it
includes 240 MB of preflight runs and the probe files); telling CREATE's support about arc-hpc-comp202's GPU.
