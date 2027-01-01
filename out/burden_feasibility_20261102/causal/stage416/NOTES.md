# Stage 416: longer training and i-Mix for four parcels (a pilot)

Rules: `RULES.md`, frozen 28 Dec 2026, 19:22 GMT, before any code (`frozen.sha256`, `frozen_at.txt`). Approved by Natalia on a card at 19:15 GMT ("Pilot: 4 parcels, plain and i-Mix"). **Nothing has been sent yet.** The brief called it stage 415; another session took that number first.

## Files
- `trainer/warm.py` (`make_warm416.py`): stage 392's trainer with two exact edits: `--init-run` is allowed with `--backbone ae`, and then loads the saved network and code map and prints "started from ...". One copy for both arms.
- `region416.py`: stage 330's `window330.py`, unchanged, around that copy. `curve416.py`: gate G2 for one run. `read416.py`: gates, readings, memorising, the words.
- `job_train416.sh` (from stage 330's job), `job_read416.sh` (from stage 384's), written by `make_jobs416.py`. `go416.sh` (from stage 404's, `make_go416.py`): sends each job once, at most five GPU jobs.
- Rehearsal only: `det416.py`, `cap416.py`, `world416.sh`, `check_trainer416.sh`, `mock416.sh`, `world416r.py`, `trial416r.sh`, `test_words416.py`, `test_go416.sh`.

## Checked on 28 Dec 2026, on made-up data only
- **G1, the trainer** (`trainer.log`): G1 PASSES. Without the options its weights equal stage 301's trainer's at steps 10, 20, 30; with `--init-run` its step 0 equals the saved network's last evaluation in every number; killed and started again it goes on from its own save and ends as unbroken; `--imix` too, and it trains as stage 392's copy.
- **Training job, both arms** (`mock.log`): L with two regions in one job, X with one region alone. Killed, started again (goes on from the save), a third start changes nothing. Refused: another saved network, a log without the "started from" line or with another file, step 0 off by .006, another setting, a missing evaluation, a clean loss that did not halve, a log without the i-Mix line, another region or arm.
- **Reading job** (`trial.log`): stage 384's reading comes out again exactly. World "better": LONGER HELPS, LESS MEMORISING, PILOT PASSES. World "level": no HELPS, not less memorising, PILOT DOES NOT PASS. An export with other people: that arm is not read, the other is. Both arms spoiled: JOB FAILED.
- **Words** (`test_words.log`) and **sending** (`test_go.log`, a stand-in cluster): each job once; one arm failed: the reading job still goes; both failed: it does not.

## Choices the rules leave open
- The reading job goes when at least one arm is whole, because the rules read the other arm alone.
- "I-Mix is a remedy, not a gain" is printed with "not a gain" only if questions 2 and 3 do not say HELPS.
- The reading job also reads stage 330's 16 regions again and stops if stage 384's numbers do not come back (1e-4).
- If a stopped job lost the step 50 line of its log, the halving check uses the next loss line up to step 1,000 (harder to pass).

## Limits and weak spots
- **D is compared only inside this pilot** (P20's D computed the same way here: the arm's four-region code in place of seed 42, F16's seeds 1 and 2 at step 20,000 beside it, 20 patterns). Never set these numbers beside stage 391's.
- L starts with seed 42 again, so it draws the same random numbers as F16 did from step 0, on another network, and with a fresh optimiser.
- The job rehearsal had 3 people a step in place of 32, 150 and 250 steps, and codes read 4 people at a time, to stay under 2 GB on the shared card. The trainer check had the full batch.
- Never run with real scans, on a V100, or with the cluster's software. i-Mix alone on a V100 has not been timed.
- A pod that comes back on another type of card cannot go on from its save: the run then starts again (the old part is set aside), which costs GPU hours. Nothing in the scripts stops at 18 GPU hours.
- One early rehearsal went above the 2 GB allowed on the PC's card (up to 3.3 GB a run, about 6.6 GB for two); so did the trainer check, most likely. Stopped when seen; the other thread's jobs went on.
