# Stage 393: left-right pilot on the memory areas (ADNI)

T1 of one side of the brain matched with FLAIR of the other side, against ordinary matching; region g09 and its mirror image, 1 mm, three seeds each. Rules: `RULES.md` (frozen, `frozen_at.txt`). Approved by Natalia at 10:30 GMT on 28 Dec 2026 (card "Run the pilot").

- `sides.py`: cuts the flipped side, the start check, the two arms around stage 301's unchanged trainer, the exports.
- `job_train.sh`, `job_score.sh`: templates; `make_jobs.py stage393 ready` fills in checksums. `go_pilot.sh APPROVED` copies `ready/`, submits, waits, prints the group result.
- `score_pilot.py` (main measure), `recount393.py` (second count), `beside_pilot.py` (described only).
- Tests on made-up scans: `run_tests.sh WORK`, `test_run.sh WORK` (real trainer), `trial_jobs.sh WORK` (whole training job); outputs beside them. WORK was `/data/natalia/parcel_ideas_28dec/pilot/work`.
- Scans, codes and exports stay on the cluster, `adni/stage393/`.

## Result (28 Dec 2026, 14:30 GMT): DOES NOT PASS, stop

272 people, step 20,000, mean of three seeds and both scans; group numbers in `result.txt` (recount agrees).

- **Rule:** 12 medial temporal own parts, today + left-right minus today + usual: +.011 [+.005, +.017]; needed .015. Condition 2 holds: minus today alone +.029 [+.023, +.036].
- So left-right codes do carry something extra, but less than was asked for. Of the +.029, +.019 also comes from one more ordinary run of the region (both sides, 64 numbers).
- Described only. Alone: left-right .095, usual .074 (+.021 [+.005, +.038]). Hippocampus own part beside today: +.016 [+.001, +.031]; alone .107 against .051. 37 own parts: +.002 [-.001, +.005].
- Bias left for the 16 measures, today / + usual / + left-right: .492 / .479 / .470; gentler adjustment .411 / .395 / .384. Left-right minus usual -.008 and -.011, small.
- Left minus right: left-right alone .014, usual alone .038, as expected (it drops what differs between sides).
- Two witnesses: the corrected bias is lower by .02 in all three codes (today .502 -> .478): no real help on ADNI.
- Memorising: left-right pairs found 1.00 in training people, .63 to .68 in validation people; usual pairs 1.00 and .99. Its held-out loss stops falling by step 5,000 to 15,000.
- The intervals of "spread" and "error" in `beside.json` lie above their points (resampling adds noise to them): do not quote them.

Cost: 196 + 102 = 298 GPU minutes, one CPU job of 8 minutes. At the start the copy loop sent one file only (ssh in a `while read` loop ate the list); pods failed for a minute until the rest was copied, nothing was sent again; `go_pilot.sh` repaired. `test_beside`, `test_score_pilot`, `test_sides`, `test_run.sh`, `trial_jobs.sh` pass on made-up scans.
