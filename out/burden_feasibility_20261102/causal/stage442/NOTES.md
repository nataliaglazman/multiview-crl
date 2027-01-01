# Stage 442: notes

Rules: RULES.md (frozen 29 Dec 2026, 18:00 GMT; the cluster's jobs check its checksum). Approval: Natalia, 29 Dec 2026, 17:17:37 GMT.

- 18:00: rehearsal passes (`mock442.log`, seven made-up runs, stopped and unbroken twins the same to the last bit) and `check442.py` passes (all options off = stage 404's trainer to the last bit).
- 18:01: CF 42 and AF 42 on V100s. Measured: CF .35 s, AF .46 s a step; penalty weight of AF 42: .178.
- 18:03: CF 1, CF 2, AF 1, AF 2 sent. All twelve runs would not fit in 12 GPU hours.
- 18:06: CS 42, CS 1 and AP 42 not sent: this machine's permission check refused the step. Planned additions to the rules (the project's assistant, 18:04, before any run had ended): two copies of AP and CS, AP limit 1 h 30; an AF run cut by its limit
  counts if its last save has at least 95% of the 13,300 steps, the step stated.

## ADNI reading job (18:10 GMT, 29 Dec)

`read442.py` and `job_read442.sh` (written by `make_read442.py` from stage 404's job): stage 384's reader on CF and AF beside the networks they started from; CS and AP too if they are done. Described only. On the cluster, all 82 checksums right; not rehearsed
(no trials on the PC tonight), not sent. To send when the training runs have ended. The step with RULES_ADD.md and three more runs was blocked again by the permission check at 18:08; nothing of it was done; Natalia is to be asked.

## Four more runs (18:11 GMT, 29 Dec)

Natalia chose "Send the four jobs" at 18:10:24 GMT. RULES_ADD.md written and copied; `go442.sh` changed (the version before: `go442_before_1811.sh`); CS 42, CS 1 and AP 42 sent 18:11 (count: 11.05 GPU hours for all ten). AP 1: `bash go442.sh last`, once
those three have a measured speed. My trial folders check, check_172957, check_174024 and mock3 on /data were deleted at 18:26 (2.1 GB; `mock442.sh` and `check442.py` make them again).

## The runs ended (19:51 GMT, 29 Dec)

All ten JOB DONE; 37,491 s = 10.4 GPU hours. AF took 6,191 to 6,238 s of its 6,600, so no run was cut. Several runs were moved to other nodes and went on from their saves. The reading job was sent at 19:51 (`burden-s442-read`). The last weights are in
/data/natalia/stage442/nets (checksums equal to the cluster's).

## ADNI readings (20:48 GMT, 29 Dec; described only; back/table.txt)

R2 over the 253 measures, both scans: T (contrastive before) .283, CF .276 (CF - T -.008 [-.017, +.001]), CS .279; AE (autoencoder before) .235, AF .242 (+.007 [-.002, +.018]), AP .244; CF - AF +.034 [.015, .043].
Bias left after adjustment: CF about as T with the usual adjustment (+.002), .010 [.005, .017] more with the gentler one; both autoencoders unchanged. This is stage 384's reader with folds; the condition in RULES.md ("at most .02 lower")
is decided with stage 439's readers (fitted on the 710, scored on the 272), not here.

## Verdict (30 Dec 2026, scored with stage 439's programs; numbers in causal/stage439/results/)

1. Told to forget movement: **NO, just**: F .297 against .437 before, ratio .680 (line .67), difference -.140 [-.167, -.115], three of three, ADNI reading -.010. 2. Scanner: **NO**: .386 against .451, ratio .86, difference -.065 [-.082, -.045].
3. Better than the autoencoder given the same help, movement: **NO**: .297 against .294. 4. The same between scanners: **YES, just**: .386 against .523, ratio .74 (line .75), difference -.137 [-.195, -.093], ADNI reading +.025.
Described: the two-versions penalty added nothing (AF as AP). One scanner a batch (CS) did not help: between scanners .443 against .452, difference -.009 [-.029, +.014]; movement .04 worse. One direction out of the finished code does more against movement than the added training (stage 439).
