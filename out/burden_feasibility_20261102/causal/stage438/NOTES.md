# Stage 438: contrastive's lead, tuned against tuned, on new people

**Status:** built and rehearsed on made-up data on 29 Dec 2026 (both jobs, the sending and the settings; logs in this folder). **Sent 29 Dec, 18:10 GMT**, on Natalia's own yes on the start card (18:09:27 GMT). Natalia chose this stage on a card at 15:49:53 GMT (at most 18 GPU hours); the start card came separately.
Rules: `RULES.md` (frozen 15:55:03 GMT, before any code). Addition, described only: `RULES_ADD.md` (frozen 16:06:48 GMT, before any run): the inner layer with 8 mm cells.

## Result (29 Dec 2026, reading job ended 22:06 GMT): CONFIRMED IN PART
Tuned contrastive (T) still reads more than the tuned autoencoder (AE) on new people, by less than half of what the paper's split showed. Both scans, two copies each, 95% intervals (`back/rule.txt`):

| | T | AE | T - AE | split a | split b | paper's split |
|---|---|---|---|---|---|---|
| reading, both scans | .277 | .258 | +.019 [.011, .028] | +.024 | +.013 | +.048 |
| reading, one scan | .264 | .228 | +.037 [.030, .044] | +.039 | +.035 | +.062 |

| bias left (AE minus T) | T | AE | pooled | split a | split b | paper's split |
|---|---|---|---|---|---|---|
| gentler, both scans | .426 | .428 | +.002 [-.003, +.008] | +.006 | -.001 | .018 |
| usual, both scans | .494 | .504 | +.010 [.007, .014] | +.012 | +.009 | .020 |

- Holds: T reads more, in both splits; less bias by the usual adjustment. Fails: the .03 line; the gentler adjustment. With one scan (described only) every one of these would hold.
- Own parts (described): faintest third +.024 [.019, .031], all 253 +.023 [.018, .028].
- Inner layer, 8 mm cells (described): +.009 [.005, .012] both scans, +.008 one scan: smaller than the codes' lead.
- Cortical thickness: no lead with both scans (-.006 [-.018, +.008]).
- T against S: +.022 in reading, but -.040 [-.066, -.016] on hippocampus volume (S: one copy a split).
- Gates G1-G5 pass (G5 within 7e-14). No copy missing. 16.1 GPU hours. No subject ID in what was brought back (`back/`, checked again here).

## What will be sent
`go438.sh` (`DRY=1` in front: every check, nothing sent) sends eight training jobs, then one reading job without a graphics card.

| jobs | what | hours each, from the real runs | limit each |
|---|---|---|---|
| burden-s438-t-{a,b}-{42,1} | T, stage 404's set-up D, 20,000 steps, batch 64 | 1.3 | 1.5 |
| burden-s438-ae-{a,b}-{42,1} | AE, stage 353's set-up C, 40,000 steps, batch 32 | 2.7 | 3.0 |

About 16 GPU hours, at most 18: the job counts its own seconds over all its starts and ends with "JOB FAILED hour limit". The inner layer's export (about a minute, on the processor) runs inside the same limit, after the run is
marked as done; it can fail without failing the run.

## Files
- `job_train438.sh MODEL SPLIT SEED`: stage 424's training job, with stage 404's trainer (unchanged, by checksum). `check438.py`: gates G2 and G3.
- `read438.py`, `job_read438.sh` (written by `make_jobs438.py` from stage 424's reading job by counted replacements): the reading; own parts through `stage424_faint/faint424.py`.
- `inner438.py`, `inner438.txt`: the addition. The exporter is stage 437's (`export437.py`, which runs stage 432's) in a folder of links to the run's own files; the reading function is the one stage 437 uses (`read432.read`). All unchanged, by checksum.
- `saved438.txt`: checksums of the 32 saved scans, lists, runs and codes. `go438.sh`: sends, waits, brings group results to `back/`.
- Rehearsals: `mock438.sh` (`world438.py`, `cap438.py`, `check_mock438.py`), `trial438r.sh` (`world438r.py`), `test_go438.sh`, `precheck438.py`, with their logs. `tested.sha256` covers what is sent and what was rehearsed.

## Choices the rules left open
- In each draw the copies are the same for every model of a split (as stage 344's `drawn`) and drawn separately for the two splits.
- G5 checks S's plain readings, its own parts (T1, FLAIR, both) and the bias left by both adjustments, each within .0005.
- T against S has one copy of each per split, so only the people are drawn again.
- Stage 353's trainer did not record a batch size; ours does, as "None" (not set). G2 accepts that one extra setting.
- The rules' words were kept as written: a lead in reading without less bias by either adjustment is "NOT CONFIRMED". The build's brief had named that case "confirmed in part"; the frozen rules decide.
- A split with one copy of a model is read with that copy, and the answer can still be "LEAD CONFIRMED"; the report says so. The reading job refuses to start again with other copies than at first.
- The go script waits when this machine's disk has under 1 GB free, and checks every file that comes back against the cluster's checksum.
- The inner layer: T, AE; the codes of the same copies are read beside by the same program and must equal the job's own reading within .0005.

## Rehearsals
All on made-up data; no real scan, code or person.
- **Training** (`mock438.sh`, twice because this machine's /home disk was full at 16:21 GMT during the first; both pass; `mock438.log`, `mock438_again.log`): all eight runs, 100 steps on 408 made-up people. One T and one AE run were
  killed after a save and went on; both equal an unbroken run to the last bit. Second starts change nothing. The hour limit ends a run with "JOB FAILED hour limit", also when it is started again. G2 and G3 refuse 24 wrong
  runs and codes. The inner layer: saved; too slow; another file of boxes; no time left; not the saved code: in every case the run stays done.
- **Reading** (`trial438r.sh`): the job itself on 430 made-up people in two splits. World with a lead: LEAD CONFIRMED; with a small lead: CONFIRMED IN PART; without: NOT CONFIRMED. Also: a second start, the pooled number by hand,
  signs that differ between splits, less bias by one adjustment or none, one copy missing, a model missing on a split, G5 moved by .0006 (refused, each kind) and .0004 (accepted), other files, other people, a cut run, every branch of the words.
  The first trial stopped at G5: the made-up reference numbers used 20 simulated studies a measure (`world384r.py`'s shortcut) and the job the real 100. Only the rehearsal was mended; its finished pieces were taken over (same codes
  to the last byte). The first "small" world came out at +.032, just over the line; a weaker one was made and run with "lead" in a separate trial (`trial438r_small.log`), so `trial438r.log` ends with FAILS for that one world's words.
- **Sending** (`test_go438.sh`): a stand-in cluster: refused sends, a send that arrives although it reports an error, an expired login, failed and unended runs, a failed reading, a full disk here, files that come back cut off, refusals.
- **Settings** (`precheck438.py`): the eight rehearsal runs against the real saved runs: only the scan folder and the output folder differ, and the rehearsal's own short lengths.

Not rehearsed: a real graphics card of the cluster, real scans, two pods of one run at the same time.

## What stays on the cluster
Every run's codes for all 1,552 people of its split's folder (1,121 trained on, 159 others, 272 test people; both scans), as stage 404's final runs export them; its checkpoints every 2,000 steps with the last one; the inner layer of the
same 1,552 people (about 108 MB a run). No script here deletes them.

A repeat of the whole reading trial with the weaker "small" world was stopped at about 18:27 GMT to save space on /data (it had passed its first world; `trial438r_whole_stopped.log`). Trial data: 31 GB in `/data/natalia/stage438_trial/`, needed by nothing.

A second whole repeat (work folder `r5`, log `/data/natalia/stage438_trial/trial438r_whole2.log`) ended at 19:12 GMT with FAILS: every world, count and refusal was right, but five side cases of the inner layer were not read. Cause: `trial438r.sh` had been changed to link large files (`cp -rl`), which follows symbolic links, so the inner layer's links came back as ordinary files. Mended in the rehearsal only (`cp -rlP`). `trial438r_inner.sh` ran the five cases again on r5's kept pieces, with two restarts of the pod before and inside the inner layer: `TRIAL 438 INNER LAYER PASSES` (19:19 GMT, `trial438r_inner.log`). The job's own files are unchanged. Trial data now 40 GB.

29 Dec 2026, about 22:30 GMT: `/data/natalia/stage438_trial` (40 GB, made-up data only) deleted on Natalia's own yes (card, 22:13:22 GMT), with `stage424_trial`, `stage404_trial` and `stage405_trial`. `stage403_trial` was left: `causal/stage426/world426.sh`, another thread's script, names it. The logs of the whole second repeat (`trial438r_whole2.log`) went with it; `trial438r_inner.sh` needs a new trial folder.
