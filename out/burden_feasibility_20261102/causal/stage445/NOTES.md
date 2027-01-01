# Stage 445: is a code safe to adjust for when its two training scans showed different damage?

Rules: `RULES.md` (frozen 29 Dec 2026, 18:38 GMT), `RULES_ADD.md` (frozen 18:43 GMT). Built from stage 364 (scans with spots, training) and stage 371 (the bias test).

- `encode445.py`: draws D's training scans and the study's scans; encodes them. `score445.py`: the study, the checks, the verdict, the table. `second445.py`: "left" and "kept" counted again, written separately.
- `job_train445.sh SEED`, `job_score445.sh` (made by `make_jobs445.py` from `job_score445.in`): the four jobs. `go445.sh`: sends them, watches, brings the table back. Start: `bash go445.sh`; dry run: `DRY=1 bash go445.sh`.
- Rehearsal, made-up data only: `world445.py` (known answers), `mock445.sh` (both jobs), `test_go445.sh` (the start script with a stand-in cluster).
- The final table: `cat out/burden_feasibility_20261102/causal/stage445/back/result.txt`

## Before training (29 Dec 2026)
- The shuffle: seed 445; the training people's T1 and FLAIR amounts correlate .022 (limit .06).
- Made-up codes, 982 people: a code that is M leaves .034 and keeps 1.001; M and d: .040 and .000; noise: 1.006 and .962.
- The reader equals stage 371's own program within 1e-15.
- The second program first differed by up to .19: it fitted later folds on numbers that earlier folds had already changed. Mended before any real number existed; it then agrees within 1e-6 on made-up codes. The first program was not changed.
- Rehearsal of both job scripts passes (`mock445.log`; the first, failed one is `mock445_first.log`), the start script passes (`test_go445.log`), and the jobs' files are listed in `tested.sha256`.
- Real scans, in the first training job (group results): stage 364's scans come out byte for byte; no voxel outside the spots changed; the training T1 scans are stage 364's byte for byte.
- Sent 29 Dec 2026: `burden-s445-d-s1` 19:16:16, `-d-s2` 19:16:23, `-d-s3` 19:16:29 GMT, on Natalia's card answer of 18:32 (`approved.txt`). The watcher (`go445.sh`, log `wait.log`) sends `burden-s445-score` once, only if all three end well.

## Result (29 Dec 2026, 20:25 GMT; read once, all checks pass)
**VERDICT: FAIL.** Main row (gentler adjustment, both scans, 3 d): S keeps 6% and leaves 93%; D keeps 51% (49, 54, 48; at least 80% asked, below 60% is a fail) and leaves 74%. D minus S per pair: +42, +48, +42 points kept, 19 points less left.
Described: with one direction taken out all codes keep about 107% and leave about 65%. The amount is read from S at R2 .95, from D at .53. 2.4 GPU hours in all. Table: back/result.txt.
