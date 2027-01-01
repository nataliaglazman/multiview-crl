# Stage 368: do the AMIGO people help the 1 mm hippocampus regions?

**Status:** rules written 27 December 2026, before any of this stage's code, jobs or results.

**Approval.** On 27 December 2026, 08:43 GMT, the owner (Natalia) chose "Yes, one copy first (about 8 GPU hours)" on the card "Train the hippocampus regions with AMIGO, as a first step?". Its text: "One 1 mm training run plus one CPU job to cut
the scans. I come back with the result before any more runs." Covered: the cut, short checks, one training copy (seed 42), its export and scoring. **Not covered:** seeds 1 and 2, the ADNI-only 48,000-step control, other regions, commits, pushes, or
more than 12 GPU hours in total. The project's assistant's brief called this stage 367; another session took that number a minute earlier.

## Rules

**What is trained.** Stage 330's networks (code F16: one network per region of the 1 mm scans, 32 numbers each, 3 mm shifts) for the regions g02, g06, g09 and g10, which hold 96% of the left and all of the right hippocampus. The training people are
ADNI's 1,121 plus stage 276's 1,549 AMIGO people. 48,000 steps, which gives each person as many looks as 20,000 steps give ADNI's people alone. Codes are saved at steps 20,000 and 48,000. Everything else is as in stage 330.

**What is compared.** The new code: the four new regions beside stage 330's other twelve regions of the same seed at step 20,000. The old code: all sixteen of stage 330's regions of that seed at step 20,000. So the two differ in four regions only.
Both are read by stage 330's reader for the same 272 people it did not learn from (710 people to learn from).

**Main measure.** The hippocampus's own part (its FreeSurfer volume with the table's top five components taken out): R2 on the 272 people, mean of T1 and FLAIR, mean of left (ST29SV) and right (ST88SV). Gain = new minus old, paired on 1,000 shared
resamples of the 272 people; 95% interval from their percentiles.

**Main reading:** the last step, 48,000, against the old code at its last step, 20,000. Not the step with the best matching loss.

- **Step 1 (seed 42) passes** if the gain is at least .015. Otherwise stop.
- If it passes, and only with the owner's further OK: seeds 1 and 2 the same way, and an ADNI-only copy of seed 42 trained for 48,000 steps.
- **"AMIGO helps"** if over three copies the gain is at least .02 with its 95% interval above 0.
- **"It is the extra people"** only if the seed 42 AMIGO copy also beats the ADNI-only 48,000-step copy with its interval above 0.
- Step 1 alone allows neither sentence.

**Reported only:** left and right by themselves, T1 and FLAIR by themselves, the whole hippocampus, the 12 medial temporal own parts, the 37 own parts, the 20,000-step reading, and the reading at each region's lowest matching loss.

**Cost.** If step 1 looks set to pass 12 GPU hours, stop and ask.

**Checks before training; if one fails, nothing is trained.**
1. With the extra people off, this stage's launcher and trainer give exactly stage 330's training (weights, evaluations, codes; made-up scans).
2. With the extra people on, training on regions cut out on the fly equals training on scans cut out and stored beforehand by other code; and a run that is stopped and continued equals an unbroken one.
3. The AMIGO scans: the extra scans and the kept list are stage 276's (checksums). In every kept scan the cut region is compared with the same person's 2 mm scan: at most 1% of scans under r = .99, and at most 1% of people with no brain in one of
   the four regions. In the training job, stage 330's own check on 16 people of ADNI and 16 of AMIGO.
4. Stage 330's seed 42 codes and weights at step 20,000 exist for all 16 regions.

**Checks before reading; if one fails, nothing is read.** Stage 330's saved seed 42 code, read again here, gives its saved numbers within .002; each code file names the right region, step and run; the people are the same, in the same order.

**What one copy can show (worked out before the runs).** From stage 330's saved resamples, chance differences between two equal copies in the main measure have a standard deviation of about .0135 from the people alone, more with training luck. So a
code that is no better passes step 1 at least one time in eight, and one that is truly .015 better fails half the time. Step 1 is a cheap filter, not evidence.

**A limit.** 173 of the 272 people are the validation people; no reading here uses them to choose a step, except the reported-only one at the lowest matching loss.

---
Everything above this line is the rules as frozen in `rules_frozen.md` (sha256 9cdf09dfc739, 08:46 GMT, 27 Dec). Below: what happened.

## What happened (27 Dec)

- **Checks 1 and 2 pass** (`checks.txt`; made-up scans, this PC). With no extra people the new launcher and trainer give stage 330's training bit for bit; with them, cutting on the fly equals scans cut beforehand by other code, also after a kill and a restart.
  First tries: one run of the check stopped because stage 301's test launcher put its own `warm.py` first on the path (copied to `det301.py` here); in the next, the run to be killed finished before the kill (the script now kills right after the first save).
- **The AMIGO scans stay in the computer's memory;** only a batch's rows go to the GPU. With them on the GPU four networks would nearly have filled a V100. The values are the same (check 2 was rerun on this version).
- **Check 3 passes** (CPU job `burden-s368-cut`, 08:57 to 09:03 GMT): checksums as recorded in stage 276; 0 of 12,392 cuts under r = .99; none of the 1,549 people lacks one of the four regions. 8.9 GB in `adni/stage368/boxes` on the cluster.
- **Check 4 passes:** stage 330's exports and weights at step 20,000 are there for all 16 regions, seeds 42, 1 and 2.
- **Training** (`burden-s368-train-s42`, one V100) started 09:03 GMT. `job_train.sh` counts its GPU minutes over all restarts and ends itself at 700 (11.7 hours). `go368.sh` (PID in `wait.pid`, log `wait.log`) then submits the scoring once, brings the
  aggregates to `back/` and applies the rules to `rules_step1.txt`. `bash progress368.sh` shows where it is.
- **Not measured with one copy:** memorisation as stage 188 defines it needs two seeds.
- **13:29 GMT: the Run:ai login on the PC had expired and was renewed by the owner.** Training was not touched by it: step 26,750, no restart, no gap in its minute log. Run:ai's list and `describe` do not show the job although it runs; its own logs do. The first
  watcher was alive and had misread nothing (it reads the job's log on the shared disk, not Run:ai), but would have given up after one refused submission. `go368b.sh` replaced it: it retries the scoring every five minutes for 24 hours, says so in
  `wait.log`, and cannot submit twice or before training has ended (`watcher.lock`, `submitted.txt`, a check of the scoring log, four done marks). It never submits training.

## Result (scored 27 Dec, 17:03 GMT)

**Step 1 does not pass: stop.** Hippocampus own part, mean of left and right, step 48,000 with AMIGO against ADNI only at 20,000: .138 against .135, gain +.002 [-.018, +.022]; the mark was .015.

| R2 on the 272 people, gain over ADNI only (.135 / .131 / .139 / .537 / .089 / .300) | step 48,000 (the rule) | step 20,000 (reported only) |
|---|---|---|
| hippocampus own part, mean | +.002 [-.018, +.022] | +.007 [-.014, +.027] |
| left | -.012 [-.036, +.009] | -.006 [-.031, +.014] |
| right | +.017 [-.009, +.043] | +.020 [-.006, +.046] |
| whole hippocampus, mean | -.015 [-.038, +.010] | -.002 [-.023, +.022] |
| 12 medial temporal own parts | +.000 [-.008, +.008] | +.003 [-.005, +.011] |
| 37 own parts | +.002 [-.004, +.009] | +.007 [+.001, +.012] |

- **Training:** all four regions reached 48,000 steps in one unbroken run; 475 GPU minutes (7.9 hours). The scoring was submitted at the first try, no login trouble.
- **Checks:** stage 330's saved code reads its saved numbers (gap 4e-15). `recount368.py`, other code without numpy, gives the same gains and intervals from the saved reads (`recount368.txt`). It repeats the averaging, pairing and intervals, not the
  fitting of the reader.
- **What it means:** no sign that the AMIGO people help these regions. One copy cannot rule out a small gain: the interval reaches +.022. Stage 276's whole-brain 1 mm gain (+.031 [+.006, +.057], three copies) did not show up here.
- **Not to be made much of:** the 37 own parts at step 20,000 are the one interval above 0 among many reported-only ones, and it is gone at 48,000. More steps did not read more on any measure.
- **Not run:** seeds 1 and 2 and the ADNI-only 48,000-step control, as the rule says.
