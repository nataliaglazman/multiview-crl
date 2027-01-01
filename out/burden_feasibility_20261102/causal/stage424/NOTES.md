# Stage 424: a batch-size round at 2 mm (whole brain), for both models

Rules: `RULES.md` (frozen 29 Dec 2026, 06:28 GMT, before any code). **Status: started 29 Dec 2026, 10:06 GMT; see "Started" at the end and `wait.log`.**

RULES.md says the card was put at about 06:50 GMT; it was about 06:25 GMT (the brief arrived here 06:27). An error in the time only; nothing else in the rules depends on it.

## What was approved
- Natalia, 29 Dec 2026, 06:21 GMT: "Continue trying to find the contrastive edge".
- Natalia's answer to the card "Run a batch-size round to widen contrastive's lead at 2 mm?", 29 Dec 2026, 06:30:57 GMT: **"Batch 128 and 256, autoencoder at 64"**. Beside that choice the card said: "Tuning runs first; final runs only for set-ups that win. At most 40 GPU hours, likely about 20. Result by tomorrow morning."
- So F (batch 256) is included and the limit is 40 GPU hours. The two approval files are made only when I am told to, after the report on this build.

## The files
| file | what it does |
|---|---|
| `job_train424.sh` | one training run (E, F or H; tuning or final), with its own limit of seconds, over all its starts |
| `job_cpu424.sh`, `tune424.py` | gates G2 and G3, and the two choices on the 180 left-out people |
| `job_read424.sh`, `read424.py` | the reading, gate G5 and the words |
| `go424.sh` | sends the jobs; adds up the hours before the final runs |
| `saved424.txt` | checksums of the 26 saved files of stages 333, 353, 384 and 404 that are used again |
| `make_jobs424.py` | writes the checksums into the job scripts; run it again after a change |

The trainer is stage 404's `warm.py`, and its wrapper `whole404.py`, both used where they are and held to their checksums; there is no copy.

## How H is scored exactly as stage 353's set-ups
`tune424.py` calls stage 353's own functions for the people, the reader, the score and the choice (`tune353.py`, by checksum). In the same job it scores the saved tuning codes of A, B, C and of stage 404's D again and stops unless their saved scores come out within .0001. So the new and the saved scores come from the same program on the same people.

## Choices the rules left open
1. Question 3, "the bias left is not less by either adjustment": read as neither adjustment's interval lies above 0. With one of the two above 0 the word is "edge in part".
2. Question 3: a reading interval wholly below 0 is also "no edge" (the rules name only an interval that includes 0).
3. "Beats it by the rule" is stage 353's rule: a new set-up takes the place only if it is more than .002 ahead; within .002 the earlier letter stays.
4. If the autoencoder's choice were stage 353's A or B, the job stops: there are no final runs of those. The saved scores give C, so this cannot happen unless the check of the saved scores has already failed.
5. Limits per run: E and H 4 GPU hours each in the tuning, F 7; the final runs share what is left of the 40, at most 1.5 times their estimate each. Before the final runs the go script adds hours used and the estimate from the tuning runs' own step times. If the sum passes the limit it sends nothing more, no reading either, and stops.
6. One day-to-day guard: a job that ends with "JOB FAILED" stops the stage; nothing is sent twice.

## What was rehearsed (made-up data only; logs beside the scripts)
- **G1** (`check_copy424.py`, on the processor, same weights to the last bit): stage 404's trainer with the autoencoder's flags leaves the weights and losses of stage 353's trainer when the batch option is left out or 32; with 64 the weights differ and the line "batch size 64 (stage 404)" is in the log.
- **Training and choosing jobs** (`mock424.sh`, `mock424f.sh`, `check_mock424.py`): the job scripts themselves in a folder laid out like the cluster's, on 340 made-up training people with scans of 48 voxels a side and 100 steps. E, F and H were killed after a save and went on; a second start changed nothing; E and H equal an unbroken run; a real out-of-memory error drops F and fails E; the limit of seconds stops a run; G2 and G3 refuse changed settings, a missing evaluation, a loss that does not halve and a person on both sides; the choice in four cases (nothing new; E; E and H; F and H). The stand-ins for the saved runs were made by stage 353's and stage 404's own jobs, and their scores came out again.
- F's run was made on the processor: under my 1.4 GB share of the lab PC's card a batch of 256 does not fit even those small scans. G2 first refused that run, rightly, because its settings say "cpu" where the saved run's say "cuda"; for the rehearsal alone that one word was changed in the made-up report (`mock424g.sh`) and the rest went on. `check_mock424.py` was then run by itself (`mock424h.sh`, `check_mock424.log`).
- **Reading job** (`trial424r.sh`, `world424r.py`) on stage 384's made-up people: a world where the edge holds and is wider, one with no edge, one where nothing new is chosen. The "saved" numbers for G5 were made by stage 404's own program on the same codes. G5 refuses a reading moved by .0002 and a bias moved by .0006, and passes one moved by .00005. Every branch of the four words was tried.
- **The go script** (`test_go424.sh`) start to end with stand-ins for ssh, scp and Run:ai: no approval; nothing new; E alone; H alone; E and H; F and H; over the limit (it stops, also when started again, and sends no final run and no reading); F dropped; failed tuning, choice and final jobs; a changed file; another trainer on the cluster; no login.
- **Settings** (`precheck424.py`): run arguments of the rehearsal's E, F, H against the real runs of stage 404's D and stage 353's C, read-only. See `precheck424.log`.
- **Card memory** (`memory424.py`): the peak grows by about 63 MiB a person for contrastive and 112 for the autoencoder at 96 voxels a side, read off from 48 and 64: batch 128 about 12 GB, batch 256 about 20 GB, the autoencoder at 64 about 12 GB, of the V100's 32. PyTorch keeps up to about half as much again, so 256 should fit but this is not certain; if not, F is dropped by the rules.
- **Main memory and cores**: the scans are held on the card, so the batch does not change the need for either. The request stays 48 GB (limit 96) and 8 cores.

## Not covered by the rehearsal
- Real scan size at 128 and 256 on a V100: the step times below are doubled from the measured .23 s at batch 64 (contrastive) and .23 s at 32 (autoencoder), not measured.
- Run:ai itself: evictions, waiting times. A pod that is moved goes on from its last save; the seconds before the move count towards the limit.
- The real 272 people's numbers: G5 is tried on made-up ones only.

## Expected GPU hours
Tuning: E 2.6, H 2.6, F 5.2, together 10.4. Final runs, three each: E 7.9, F 15.6, H 16.
| chosen | GPU hours |
|---|---|
| nothing new | 10.4 |
| E | 18.3 |
| H | 26.4 |
| E and H | 34.3 |
| F | 26.0 |
| F and H | 42: over the 40, so the go script would stop before the final runs and ask |

## A fault of a test, not of a job
`trial424r.log` ends with "TRIAL 424 READING FAILS" because the test script looked for "): YES" where the program rightly writes "]: YES". It was the only failed line of the run; the mended search finds the text in the same saved output (end of the log). A second fault in the test script (a wrong file pattern for pieces that could be kept) only made it do some work twice.

## Dry runs, 29 Dec 2026, 09:06 GMT
`dry424.log`: without the approval files, so without F: E, H, the choice, at most six final runs, the reading. `dry424_F.log`: the same script in a copy of this folder (`/data/natalia/stage424_trial/dryF`) with a made-up APPROVED_F: E, H, F first. Both pass; 116 files on the cluster, 26 of them saved results, are the checked ones. The real start without `APPROVED` is refused. Checksums of the rehearsed files: `tested.sha256` (23 files).

## Started
- Natalia chose "Yes, start it now" on the card "Start the batch-size round on the cluster now, from the lab PC?", 29 Dec 2026, 10:05:11 GMT. (A first try at 09:08 was blocked by auto mode before anything ran; nothing was sent then.)
- Dry run with F passed at 10:06 (`dry424_start.log`). `go424.sh` started 10:06:40; tuning runs sent 10:06:58 (E), 10:07:04 (H), 10:07:11 (F).
- If the PC restarts: `bash go424.sh` in this folder; it skips what `submitted.txt` names. A failed job is not sent again.
- The reading job's whole trial again with the mended search text (`trial424r_again.log`): "TRIAL 424 READING PASSES", 10:58 GMT, 29 Dec 2026. Files covered by `tested.sha256` unchanged.

## The choice (15:20 GMT, 29 Dec 2026): no new set-up
Scores on the 180 left-out people (one seed, mean of one scan and both): contrastive D (64) .379, E (128) .359, F (256) .335; autoencoder A .332, B .335, C (32) .342, H (64) .341. Kept: D and C. No final run; the 40-hour stop was not reached. Tuning used 36,399 s = 10.1 GPU hours.
Not separated by this design: E and F raise the batch AND the number of look-alike neighbours together (63, 127, 255 of 941 people), so F's batches are less alike than D's. Step count and learning rate were also kept.

## The reading (15:47 GMT, 29 Dec 2026; `back/rule.txt`, `back/result.json`): stage 404's comparison again
1. T2 - T: no, not chosen in the tuning. 2. AE2 - AE: no, not chosen in the tuning. 3. T - AE, both scans: reading +.048 [.026, .067], bias left less by .018 [.006, .032] (gentler) and .020 [.011, .028] (usual): EDGE HOLDS, **but this repeats stage 404's comparison and is no new evidence**. 4. W = 0 by construction: the same.
G5 passes: stage 404's T, S and AE exactly. No subject ID in `back/`. `go424.sh` ended 15:48:08. The faintest-third add-on (`../stage424_faint/`) is not sent; it waits for Natalia.
