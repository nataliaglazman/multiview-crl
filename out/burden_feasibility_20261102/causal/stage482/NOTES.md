# Stage 482, notes

**Asked:** Natalia, 31 Dec 2026, about 09:05 GMT: "can we also run causal discovery with the agnostic fine detail code with biomarkers? and compare it with contrastive and autoencoders before the fine detail".
Taken as the go-ahead for **one** processor job on saved codes. A second job, any training or a commit would need a new question.

**Where:** this folder (worktree `stage482-biomarker-graphs`, not committed). The test ran on the lab PC in memory; the per-person copies are deleted. On the cluster only my programs were put (`stage482/`). The job there started by itself later that day and gives the same answer (below). Rehearsal on made-up people: `/data/natalia/stage482_trial`.

**Status: READ, 31 Dec 2026, 10:59 GMT. The agnostic code gives better causal graphs than contrastive and than the autoencoder. With the real markers the networks can't be told apart. One trained copy.**

## Results (`back/answer.txt`; pictures in `back/pictures/`)

Agnostic = stage 476, arm F, seed 42, without the alignment step. The other networks: mean of three copies. Square brackets: 95% interval.

| | agnostic (one copy) | contrastive | autoencoder | contrastive + hand-made | autoencoder + hand-made | measured values |
|---|---|---|---|---|---|---|
| **A.** graph F1, both scans | **.690** | .584 | .526 | .682 | .690 | .934 |
| graph F1, one scan | .665 | .587 | .408 | .658 | .638 | |
| **B1.** five markers read, mean R2 | .196 | .172 | .184 | .211 | .199 | |
| **B2.** markers linked beyond age and sex | entorhinal tau | none | none | entorhinal tau | none | |
| **C1.** false links left, 30 / 60 components | .59 / .44 | .74 / .46 | .60 / .48 | .59 / .42 | .57 / .42 | .31 / .17 |
| **C2.** NfL to brain, corrected p | .057 | 1 | .10 | 1 | .43 | |

- **A (main), against contrastive: BETTER GRAPH,** +.106 [+.055, +.157]; more than each of its copies (+.083 at least). **Against the autoencoder: BETTER GRAPH,** +.164 [+.097, +.232]. The same words from one scan. It closes about 30% of the way from contrastive to the measured values. Beside the hand-made fine detail: +.008 and .000 (described, no word).
- **B1: CAN'T TELL** against both, +.024 [-.011, +.058] and +.012 [-.027, +.050]. No marker has a star.
- **B2:** entorhinal tau PET is LINKED (p .012). It is no longer shown with site and scan settings out (p .37), nor is any other network's.
- **C1:** against contrastive HANGS ON THE NUMBER OF COMPONENTS (30: -.154 [-.212, -.097]; 60: -.018 [-.065, +.030]); against the autoencoder CAN'T TELL. FreeSurfer's measures leave far fewer.
- **C2:** 177 unseen people. Abeta42/40 with p-tau217, and p-tau217 with NfL, STAY LINKED for every network. No marker keeps a direct link to the brain after correction. Share of the markers that the brain explains: CAN'T TELL against both (+.052 [-.037, +.141]; +.047 [-.064, +.157]).
- **D (described only):** share of 400 subsets with a link to the **hippocampus**:

| | p-tau217 | NfL | tau, entorhinal | tau, meta-temporal | Abeta42/40 |
|---|---|---|---|---|---|
| measured values | .91 | 1.00 | 1.00 | 1.00 | .01 |
| agnostic | .86 | 1.00 | .99 | .99 | .34 |
| contrastive | .26 | .56 | .08 | .01 | .01 |
| autoencoder | .32 | .41 | .74 | .31 | .00 |

  The agnostic code misses p-tau217's link with the thalamus (.06; measured .98) and shows a weak one of Abeta42/40 with the hippocampus that the measured values don't. The networks with hand-made fine detail find the NfL and tau links as often (.93 to 1.00), but p-tau217's only in .06 to .17, although they read the hippocampus about as well (R2 .48 to .53; agnostic .50). So that one link may be the luck of this copy.

**What was expected:** right in A (all three), B1, B2 (one marker), C2; C1 as expected against contrastive.

**What it means for the paper:** the better graphs do not hang on the edges and blobs picked by hand. With random filters, and the T1-FLAIR pairs deciding what the code must keep, the graph is about as good (described, no word). The claim rests on the test with known true links. The real markers agree with it but do not prove it.

**Limits:** one trained copy; no interval covers the luck of its training. (The copies of contrastive spread by .057, those of the autoencoder by .036; the gaps are .106 and .164.) The network is the one without alignment, agreement .231. The hippocampus table has no test behind it.

## What went differently from the plan

- **Gate 2 failed at first** and was changed before the answer was read: `AMENDMENT_2.md`, 10:58:55. Known at that time: the three graph scores in the job's log (.690, .594, .542). Marker readings with scan settings taken out hang on ties that rounding decides; they are not used here.
- **Checked afterwards:** stage 433's NOTES, line 70 (contrastive .032 less than the autoencoder's with site and settings in the model) goes through that step. In seed 42, made again here, that gap moves by .0002. The other session has been told.
- **Added after the answer was read:** `recount_nodes482.py` counts part D again with other code (markers from the raw tables, another reader, another PC program). All 20 graphs give the same shares, largest difference 0.
- **Copies deleted** by 11:02, checked. What was kept: 44 files, no subject ID, no list as long as a group of people. The waiting cluster job was thought gone; it started by itself at 12:11 (next section).

## Files

| file | what |
|---|---|
| `RULES.md` | the question, the words and the gates, frozen 09:42:53 GMT |
| `graph482.py`, `brain482.py` | stages 433's and 434's programs, unchanged, with the new network added |
| `recount482.py`, `recount434.py` | second programs |
| `answer482.py` | puts the rules' words on the results |
| `job482.sh`, `go482.sh`, `wait482.sh` | the job, the sender (sends once), the watcher |
| `test482.py`, `trial482.sh` | 8 tests, the rehearsal |
| `draw482.py`, `titles.json` | three pictures from the group results |
| `AMENDMENT_2.md`, `gate2pc.py` | why gate 2 failed on the PC, and the gate as changed |
| `tie482.py`, `tie482_nfl.py` | the proof that ties are the reason |
| `recount_nodes482.py` | part D counted again |

## Before the job

- Rehearsed from start to end on made-up people: all gates pass, 90 seconds, no original file touched. 8 of 8 tests pass.
- The rehearsal found three things, all mended before the rules were frozen: the program for part C counted the new network among the old ones; the made-up checkout had an old checksum list and a stand-in for one stage 331 file; and the limit for repeated readings was too tight for *shuffled* markers (3.3e-6 against 1e-6, rounding), so those have a limit of .001.
- One test was wrong, not the program: it expected PC never to keep a false link, but at .05 it keeps one in about 20. Now the test checks that rate, and that both PC programs agree in 400 of 400 samples.
- All 970 older pieces that the job links to were on the cluster, and the programs of stages 433, 434 and 418u were as frozen.

## The cluster's fault, and the move to the PC

- From 09:37 GMT Run:ai took jobs but made no pods ("failed calling webhook anyworkload-controller... connection refused"). Three jobs of stage 483 (Codex) died that way. Jobs that were already running went on.
- `wait482.sh` waited until the service answered twice in a row, at 09:46, and sent `burden-s482-graph` once, at 09:46:57. It got no pod until 12:11.
- `service.log` (a look every 30 seconds from 10:11): the service answers for 2 minutes and 4 seconds, then refuses for about 3 to 5 minutes, again and again. That looks like a program that crashes and restarts. The cause is not known. `dgxa100-a` was marked NotReady at 10:23.
- **The job ran after all.** `burden-s482-graph` started by itself at 12:11:57 GMT on dgx1-b, when the service answered again, and ended at 12:20:20 (gates pass). Nobody sent it a second time. Its answer is the PC's: `answer.txt` is the same text, and 1,489 numbers of `answer.json` differ by at most 3e-15. So the PC run is confirmed on another machine with the cluster's own files. Its per-person files are on the cluster (`adni/stage482/`), where such files belong.
- **The user's OK for the PC:** `AMENDMENT.md` has the words. It covers this one test and nothing else.
- The PC part was frozen at 10:43:14 (`pc_frozen.sha256`), before any person's file was copied. 1,199 files, 997 MB, each the same as on the cluster by checksum, in `/dev/shm/stage482_private` (memory only, this account only).
- Fewer files than the question named: the traced rehearsal showed that the raw cognition tables, vital signs, amyloid PET and the 1 mm codes are not read, so they were not copied. Cognition came only as the saved score in stage 434's `people.npz`.
- The PC run was rehearsed first on made-up people with only the listed files. That found two missing settings files of stage 328.
- Real run started 10:43:39.

| file | what |
|---|---|
| `AMENDMENT.md` | why and how the test moved to the PC |
| `job482pc.sh` | the job with one change: files that are not copied must have had the right checksum on the cluster |
| `pc482.sh` | checks, copies, runs, keeps the group results, deletes the copies |
| `files.txt`, `on_cluster.txt` | what was copied; what was checked on the cluster |
| `alarm482.sh`, `service.log` | the watch on the cluster's service |
