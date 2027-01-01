# Stage 301: exact resume for runs that Run:ai moves (rules written 21 Dec 23:35, before any code or test)

Claimed 21 Dec 23:34 by desktop session 4c7f61e5. The user: "can we make sure that if a job gets pre-empted it can
re-start without starting at the begininng".

## Why

- Run:ai moves running preemptible jobs to other nodes, and a moved job trains its unfinished runs again from step 0.
  On 21 Dec: stage 285's seed 170 restarted at about 21:20 from step ~20,000 of 40,000 (three restarts in that stage);
  stage 295's `a10-8-a` started four times and had 6 of 60 runs done after six hours; stage 288 lost two runs 800
  steps from the end.
- Asking Run:ai not to preempt does not help: the project's GPU quota is 1 (27 GPUs were in use at 23:27), and a
  non-preemptible job must fit inside the quota.
- The job scripts start again from step 0 on purpose: the trainer saves only the networks (and the prediction maps
  and whitening) every 2,000 steps, not the optimiser, the momentum copy, the random-number streams or the batch
  sampler's place, so a run continued from `model.pt` would not be the same computation (stage 259 measured what a
  plain `--init-run` start costs). Starting again from step 0 repeats the computation exactly, so only time is lost.
- Stage 259's `--carry-state` blocks carry the optimiser and momentum copy but draw new random numbers in each block,
  so its chain is not one unbroken run. This stage makes the continued run the same computation as an unbroken one.

## What is built

- **`warm.py`:** stage 267's warm.py (cee2a4d38d02) with one added option, off by default:
  - `--resume-every N`: every N steps, after the step's update (and after its evaluation and `model.pt` when it has
    them), write `resume.pt` in the run folder, atomically (a temporary file, then a rename). It holds the step; the
    run's arguments; the GPU's name; the trainer's sha256; every network's weights and buffers and each module's
    train/eval flag (encoder, TailCode or the autoencoder head, prediction maps and momentum copy, and the other
    optional parts); the whitening's tensors as kept (double); the optimiser(s); the state of every numpy stream
    (batches, jitter, the others); torch's CPU and CUDA random states; the code-batch sampler's neighbourhoods, seed
    and how many batches it has given; the running 50-step loss sums; the elapsed time; and the evaluation history.
  - When the run folder holds a `resume.pt` written by the same arguments, trainer and GPU type, the trainer sets
    everything back from it after its usual setup, rebuilds the sampler from the saved neighbourhoods and seed and
    draws the batches it had already given, and continues at the next step. It prints one line naming the step. It
    skips the step-0 evaluation, and drops evaluation rows after the saved step (they are made again).
  - A `resume.pt` from other arguments, another trainer or another GPU type is refused with a message (exit code 3).
  - After the last step it prints DONE, then deletes `resume.pt`.
  - Refused with `--queue` and `--remainder-units` (their extra state is not saved). No current stage uses them.
- **`run_resumable.sh LOG RUN -- COMMAND…`**, for job scripts: a run whose log ends in DONE is skipped; a run with a
  `resume.pt` from this GPU type has its log cut to the lines up to the saved step, gets one "resumed" line, and the
  same command continues it (output appended); any other partial run is moved aside, as the job scripts do now, and
  trains from step 0.
- **`resume301.py`:** prints a `resume.pt`'s step, GPU and trainer (for the wrapper), and cuts a log at a step.

## Gates (each a short run on the PC's RTX 3090, 300 steps; written before any test)

The two commands: stage 296's E command (stage 277's E10: `--backbone ae --cut-residual`, code batches) and stage
295's recipe command (TailCode, the prediction term, the residual channel, code batches), both with jitter, both with
`--code-batches 50` so the sampler is rebuilt within the test, records every 100 steps, `--keep-checkpoints` (E).

- **C, the copy:** with `--resume-every` off, stage 301's warm.py ends in the same files as stage 267's: every tensor
  of `model.pt` and of each kept checkpoint equal, and `report.json`'s history equal but for timing fields. For the
  recipe command, also as stage 145's copy of the cluster's warm.py (69506dc92387) does.
- **S, saving changes nothing:** with `--resume-every 60` and no stop, the same files as with it off.
- **R, resume is exact:** the same run, stopped with SIGKILL after step 150 (the last save at step 120, which is not a
  rebuild step and not a multiple of 50, so the resume draws again 20 batches from the sampler built at step 101 and
  sets back part-way loss sums), then started again through `run_resumable.sh`, ends in the same files as the
  unbroken run of S, and its log's step lines are those of S's log but for the seconds-per-step figure. For both
  commands. A second stop during the continued run, then a second resume, gives the same files again (E only).
- **G, GPU type:** a `resume.pt` whose GPU name is not this GPU's is refused by the trainer, and `run_resumable.sh`
  then moves the run aside and trains from step 0 (tested with a stand-in name).

If C or S fails, the copy is not used. If R fails, the missing state is found and the test run again (a rule change
recorded here, before any stage uses the copy).

## Not covered

- V100 and A100 are not tested here. Within one GPU type, starting again from step 0 is only the same computation
  if training is deterministic there, which the study already relies on (the frozen recipe was byte-identical across
  CREATE's and Run:ai's A100s). A resume needs nothing more than that.
- A move to another GPU type is never resumed (stage 71a: one GPU type per comparison).
- Stage 275's parcel trainer (stage 285) and the ADNI and other trainers are not changed. The same code can be added
  to them later.
- No running stage is changed. Stages 285 and 300 finish before this could be used. Stage 295 (51 runs left) could
  use it only through its own session's amendment, before its first read, and with the user's OK to resubmit.

## How a stage uses it

- Train with stage 301's warm.py and `--resume-every 1000` (a move then costs at most 1,000 steps, about 5 minutes
  on a V100), through `run_resumable.sh` in the job script. Gate W names this trainer's sha256 and accepts the
  option. Each resumed run is listed (its log's "resumed at step" lines).

## First test run (21 Dec 23:42 – 22 Dec 00:33, `test301.sh`, `tests/`): two faults, no verdict on resume

- **A fault in the test, not the trainer:** `run_resumable.sh` called `resume301.py` with the system `python`, which
  has no torch, so every stopped run was moved aside and trained again from step 0 (`tests/*/wrapper_*.log`). No run
  was resumed, so gates R, R2 and G were not tested. The test now exports its `PY`; a job script must set `PY` to the
  container's python.
- **The E command is not deterministic on the PC's GPU.** Two unbroken runs of stage 296's E command (stage 267's
  trainer and this copy with the option off; also this copy with the option on) differ from about step 50 (step-100
  loss 7.382, 7.408, 7.422; the largest weight gap at step 300 about .004). The copy is not the cause: the three
  pairs differ about equally, and with PyTorch's deterministic algorithms (`det301.py`, a launcher that sets them and
  runs the trainer unchanged) two runs of the same command are byte-identical (60-step probe, `tests/probe/`), at
  about three times the seconds per step. So, on this GPU, a run of the E command started again from step 0 is not
  the same computation as the one that was stopped; it is another draw of the same training. (Stage 288's retrains
  on V100s and stage 279 on A100s matched their originals, so this may hold for this GPU or this network only; not
  checked here.)
- **The recipe command is deterministic on this GPU without that launcher:** gate C (stage 267 against this copy,
  option off) and gate S (option off against on) give the same files, every tensor and the report; the run that was
  meant to be resumed and instead trained from step 0 also gave the same files.
- Gate C against the cluster's warm.py did not run: that file reads `reference/flags.txt` from its own folder.

## Amendment 1 (22 Dec 00:45, before the second test run; `test301b.sh`, `tests2/`)

- **E command:** every run of gates C, S, R, R2 and G under `det301.py`, so that the gates test the resume and not
  the GPU's rounding. Shorter runs for the slower algorithms: 100 steps, records every 50, code batches rebuilt every
  25, `resume.pt` every 30. Gate R: stopped after the step-76 line (last save at step 60: not a rebuild step, not a
  multiple of 50, 10 batches drawn again from the sampler built at step 51, the loss sums part-way). Gate R2: stopped
  after the step-50 line (save at step 30) and again after the step-76 line (save at step 60). Gate G: the trainer
  must refuse the stand-in copy (exit 3, "resume refused"), and the wrapper must move it aside and start it from step 0
  (stopped once the new log shows step 0).
- **Recipe command:** as it runs (deterministic here). Gate R again (300 steps, stopped after the step-150 line, last
  save at step 120), against the first run's unbroken run `tests/r/runs/r301on`; gate C against the cluster's warm.py
  again, with a copy beside a link to `reference/` (`tests/orig/`), against the first run's `tests/r/runs/r267`.
- The gates' words are unchanged.

## Second test run (22 Dec 00:36–01:04, `test301b.sh`, `tests2/`): the gates

Every pair compared below ended in byte-identical files: every checkpoint's file bytes equal (so every tensor),
`report.json` equal but for its arguments, and the logs' step lines equal but for the seconds per step.

- **E command, under `det301.py`** (`tests2/e.txt`):
  - **C passes:** stage 267's trainer against this copy with the option off: `model.pt`, `model_00050.pt`,
    `model_00100.pt`, the report (3 evaluation rows) and the 9 step lines the same.
  - **S passes:** the option off against on (`resume.pt` every 30 steps): the same.
  - **R passes:** stopped after the step-76 line; `resume.pt` held step 60; the wrapper cut the log at step 60
    (dropped one line) and the trainer printed "resumed at step 60 … 10 batches drawn again from the sampler built at
    its last rebuild"; the finished run is the same as the unbroken one.
  - **R2 passes:** stopped after the step-50 line (save at step 30, 5 batches drawn again) and after the step-76 line
    (save at step 60): the same files again.
  - **G passes:** the trainer, given the copy whose `resume.pt` names a stand-in GPU, exits 3 with "resume refused: …
    written by trainer 74919e5963e4 on Stand-in GPU; this is trainer 74919e5963e4 on NVIDIA GeForce RTX 3090"; the
    wrapper then moved the run and its log aside (the refusal is in the moved log) and started it again from step 0
    (its new log has no resume line and begins with the step-0 evaluation).
- **Recipe command, as it runs** (`tests2/r.txt`): **R passes.** Stopped after the step-150 line; `resume.pt` held
  step 120; "resumed at step 120 … 20 batches drawn again"; the finished run is the same as the first run's unbroken
  `r301on` (the model, the report's 4 evaluation rows and the 16 step lines).
- Trainer: `warm.py` 74919e5963e4: stage 267's cee2a4d38d02 with 169 lines added. Three lines changed, each now under a condition that holds whenever the option is off: the run folder's creation, the step-0 evaluation and the loop's first step.
- **Recipe command, gate C against the cluster's warm.py passes:** stage 145's copy of 69506dc92387, run from
  `tests/orig/` beside a link to `reference/`, against stage 267's trainer (the first run's `r267`): the same model,
  report and step lines. With the first run's gate C (stage 267 against this copy, option off), this copy trains the
  recipe as the cluster's warm.py does, on this GPU.

## Verdict (22 Dec 01:10)

**Resume is exact.** Every gate passes (C, S, R, R2 and G for the E command under deterministic algorithms; C, the
cluster's warm.py, S and R for the recipe as it runs). A run stopped by SIGKILL and continued from `resume.pt` ends
in the same files as the unbroken run, after one stop or two, with the saves away from rebuild steps and with the
loss sums part-way. A save from another GPU type is refused and the run starts again from step 0.

- **Found on the way:** on the PC's RTX 3090, stage 296's E command is not deterministic run to run (it differs from
  about step 50); the recipe is. A restart from step 0 of an E run there is another draw of the same training, not a
  copy. Resume needs no more than that: where training is deterministic, a resumed run is the unbroken run; where it
  is not, it is as good a draw as a restart, and it keeps the steps already trained.
- `resume.pt` is about 12 MB for the E command and 17 MB for the recipe (the networks, AdamW's two moments, the
  neighbourhoods); writing it every 1,000 steps costs nothing measurable.
- ~~Not used by any running stage. Stage 295 (recipe, Run:ai A100s and CREATE) could adopt it only by its own
  amendment before its first read and with the user's OK to resubmit; this copy trains the recipe as the cluster's
  warm.py does (gate C above, on the 3090).~~ (withdrawn 22 Dec 01:55: stage 295 adopted it at 01:51 without resubmitting a job; see "Adopted by stage 295" below)
- Test outputs: `tests/` (first run, 216 MB) and `tests2/` (81 MB); the verdict lines are in `tests2/e.txt`,
  `tests2/r.txt`, `tests/r.txt`.

## Files

- `warm.py` (74919e5963e4), `run_resumable.sh`, `resume301.py` (da1d4f253b04 from amendment 2); `det301.py` (the test launcher); `compare301.py`;
  `test301.sh` (first run), `test301b.sh` (second run), `test301_orig.sh` (stopped before it trained: it would
  have run the cluster's warm.py without deterministic algorithms; its check was folded into `test301b.sh r`).

## Amendment 2 (22 Dec 01:33, before its test; `tests3/`): the log cut

Stage 295's session pointed out (22 Dec 01:18) that when a stopped job's log lacks its last lines, the cut keeps every
line and the finished log has a gap in its step lines. Checked here:
- **When it can happen:** the trainer flushes every step line and writes `resume.pt` after that step's lines. A job
  whose process is killed while its node keeps running leaves the log complete up to the save. A gap needs the node
  to fail between a save and the log's write-back (the kernel writes the open log back about every 30 s; `resume.pt`
  is flushed when `torch.save` closes it).
- **Two faults in `resume301.py`'s cut, neither in the trainer:**
  1. Its message names the save step as the last step kept even when the log's last step line is earlier.
  2. A step line that begins with NUL bytes is not seen as a step line. Run:ai logs have held NULs after pods moved,
     so such a line past the save would be kept, and appear twice once the run continues.

**Change** (`resume301.py` only; the trainer, its sha and `run_resumable.sh` stay as tested):
- The cut drops NUL bytes from the log and finds step lines on the cleaned lines.
- It reports the last step line it keeps.
- It ends the kept log with one line when that step line is below 50 × ⌊S/50⌋ for a save at step S. That is the
  last step at which the trainer prints its loss line, and the step-0 evaluation line counts. The line reads: `log
  lines after step K were lost when the job stopped; training continues from the save at step S`, or `the log held
  no step line; …`. It does not begin with "step", so the cut and step-line comparisons do not count it.

**Test** (CPU, no training):
- **T1:** on the second run's finished logs (`e301on`, `ekill`, `ekill2`, `eg`), cut at steps 30 and 60, and the
  first run's `r301on`, cut at step 120, the new cut's output is byte-identical to the old one's
  (`tests3/resume301_v1.py`).
- **T2:** a log missing its lines after the step-26 line, cut at step 60, keeps every line and gains the gap line.
  The same log cut at step 30 gains none.
- **T3:** a log whose first step line past the save begins with NUL bytes is cut there. The result holds no NUL and
  equals the cut of the clean log. NULs inside the kept lines are dropped and nothing else changes.

If T1 holds, the gates' verdicts stand for the new helper: a log without a gap or NULs takes the same path through
the cut.

### Amendment 2's test (22 Dec 01:38; `tests3/test_cut.py`, output in `tests3/test_cut.txt`)

- **T1 holds on 9 of its 10 inputs** (byte-identical outputs, no gap line, no NUL), and **fails on the tenth as
  written**: `eg`'s log cut at step 60. Gate G killed that run right after its step-0 evaluation, so its log ends at
  step 0. A cut at step 60 is therefore the case the change marks. Checked after the failure: the new output is the old
  one plus the single line `log lines after step 0 were lost when the job stopped; training continues from the save at
  step 60`. Nothing else differs. The input list was written without looking at how far that log ran.
- **T2 passes:** a gap at step 60 keeps all lines and adds the gap line; no gap line at step 30. A log with no step line
  at all gets `the log held no step line …` (checked beyond the list).
- **T3 passes:** with 37 NUL bytes before the step-76 line, the new cut stops there and equals the clean log's cut.
  The old cut kept that line, so the step-76 line would have appeared twice. NULs inside kept lines (14) are dropped
  and nothing else changes.
- **The gates' verdicts stand for the new helper.** T1's nine identical inputs include the finished logs of every run
  the gates continued (`ekill` and `ekill2` at steps 30 and 60, `rkill` at step 120). The wrapper's other paths do not
  use the cut.
- `resume301.py` is now da1d4f253b04 (was ba6408e932d3, kept as `tests3/resume301_v1.py`). The trainer (74919e5963e4)
  and `run_resumable.sh` are unchanged.

## For a stage that adopts it on Run:ai (from stage 295's session's checks, 22 Dec 01:18)

- The cluster checkout (3b83c41) holds neither `causal/stage301/` nor `causal/stage267/`. Every one of the 64
  repository files this `warm.py` imports has the same sha256 there as on the PC, so copying `warm.py`,
  `run_resumable.sh` and `resume301.py` is enough.
- Every stage 295 job start so far names one GPU type, NVIDIA A100-SXM4-40GB, so a save made there is not refused
  for its GPU when the job moves.
- A running Run:ai job reads its job script again only when it is moved. Replacing the script by a rename switches
  only the jobs that move afterwards; their first start under the new script trains from step 0.
- ~~Stage 295 has not adopted it (its session put the question to the user, 22 Dec 01:18).~~ (withdrawn 22 Dec 01:55: adopted at 01:51, below)

## Adopted by stage 295 (22 Dec 01:51; recorded here 01:55 from its session's message)

- Stage 295's session switched its Run:ai jobs to this trainer at 01:51 (the user: "Switch them"). No job was
  deleted, submitted or interrupted. A job that Run:ai moves from then on starts under job script 2, which runs the
  copies below through `run_resumable.sh`. The record is in `causal/stage295/NOTES.md` (its fourth amendment and
  "Switched to job script 2").
- **The copies on Run:ai:** `out/burden_feasibility_20261102/stage301/` in the checkout holds `warm.py`
  (74919e5963e4), `run_resumable.sh` (66e1cef73170) and `resume301.py` (da1d4f253b04), the same files as here.
  Stage 295's job script checks warm.py's sha256 at every job start.
- **These three files are frozen, on the cluster and here.** A changed cluster `warm.py` would send every stage 295
  run back to the cluster's own trainer from step 0, and saves from another trainer are refused. A revision of stage
  301 goes in a new folder (on the cluster too) under a new stage number. Its record stays these files' record.
- **Stage 295's PC tests** (90-step recipe runs on the 3090 through its job script,
  `causal/stage295/runai/test_job_resume.sh`):
  - A run by the cluster's trainer stopped after step 60 is moved aside and trained by this copy from step 0.
  - A run by this copy stopped after step 60 (save at step 50) and continued ends with `model.pt` byte-identical to
    an unbroken run by the cluster's trainer.
  - A copy made to fail at its start, or one differing by one byte, sends the run to the cluster's trainer.
- **Not yet seen:** this copy has not trained on an A100 or in the cluster's image. Stage 295's gate G3
  (`causal/stage295/copy295.py`) checks every run finished under the copy against its earlier unfinished log by the
  cluster's trainer, line by line at every step both hold. Its session will report only a difference.
