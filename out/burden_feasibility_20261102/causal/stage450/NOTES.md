# Stage 450: a throwaway matching network behind the 512 numbers (notes; the rules are RULES.md)

Asked by Natalia on 29 Dec 2026, 19:11 GMT; a yes at 19:33 GMT to PREPARING it. Nothing is sent before a second yes on a card.

**Start:** `bash go450.sh` here (log wait.log; group results come to back/). `DRY=1 bash go450.sh` checks and sends nothing. After a restart of this PC run it again: nothing is sent twice.
**Budget on the card:** three trainings (limit 1.6 h each), one job on changed scans (limit 900 s), one CPU job: at most 5.1 GPU hours.

## Rehearsed on made-up data
- G1, check_copy450.log: with the option off, stage 404's weights exactly; with the head the run starts the same and then differs; wrong combinations of options are refused.
- mock450.log: the training job, refusals, the hour limit, killed after a save and started again, the job on changed scans, a swapped code refused. Killed and continued against unbroken: .0019 at most; two unbroken runs differ by .0018 on this card (repeat450.log), so that is the card and not the restart.
- G2: in mock450.log its three lines show a TypeError, because the test's pattern for the log matched two files. Corrected; g2_again450.log has the three right answers. The job was not affected.
- test_go450.log: the go script. A stand-in for copying was wrong at first; the script was not.
- trial450r_first.log: the first made-up world came out "CAN'T TELL" about style, because it had too few people for a weak brightness signal; the word followed the rules. The world was made clearer, and all three worlds run again (trial450r_helps/style/same.log).
- Fixed on the way in read450.py: the memorising step looked up seeds by the wrong kind of key (it stopped, it gave no wrong number).

## Limits seen while preparing
- The brightness check is not sharp: on real scans one network's reading has an interval of about .05 either way (stage 420), so "CAN'T TELL" about style is a likely answer.
- Not rehearsed: full-size scans on a V100 with the head. Time is stage 404's, 79 minutes a run; the head adds next to nothing.
- Made-up data to clear later: /data/natalia/stage450_trial.

**Started:** Natalia chose "Yes, start them now" on the card, 29 Dec 2026, 20:30 GMT; go450.sh run once, 20:31 GMT.

**Result (22:19 GMT):** H - T reading -.062 [-.077, -.047], NO GAIN; own-part drop .145 / .403, MUCH LESS; STYLE CREEPS IN (agreement). Idea dropped. back/rule.txt. The made-up trial data were deleted.
