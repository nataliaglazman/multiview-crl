# Stage 426: small matches and a fine-detail task inside four parcels (a pilot)

**READ 29 Dec 2026, 18:03 GMT: THE PILOT DOES NOT PASS. Small matches +.007 [-.003, +.017], can't tell; fine-detail task -.025 [-.034, -.016], no gain worth having.** Four parcels, one copy each. Results at the end. Both arms were sent at 11:33 GMT (`burden-s426-s`, `burden-s426-t`; 13 GPU hours at most, approved 11:30:55 GMT, AMENDMENT.md). Claimed 29 Dec 2026. Natalia, 29 Dec 2026 07:56:19 GMT: "I think we should also continue working on the parcel networks to improve them". 07:57:43 GMT, on the card "Train four parcels with the two additions that helped the whole-brain network?": "Try both on 4 parcels". Beside it: "Small matches in 4 networks, the fine-detail task in 4 others, one copy each. About 8 GPU hours, 11 at most, then one scoring job."
Covers, once each: 8 runs (g03, g05, g09, g10, seed 42, 20,000 steps), rehearsals inside the 11 hours, one scoring job without a GPU. Not covered: a second try, other parcels, seeds, settings, models, pushes.

- `RULES.md` frozen 2026-12-29 08:02 GMT, sha256 81b44cc285dc, before any code. Nothing is sent before the checks pass and the file APPROVED is there (made only when the project's assistant says so).

## Files
- `boxes426.py` → `boxes426.npz`: each parcel's 16 boxes, its mask, and the places 6 mm or more from another parcel. No person's values.
- `trainer/`: copies of stage 420's `warm.py` and `local420.py`, stage 415's `local415.py`, stage 418's `fly418.py`; checksums checked at every start. No edit: `add426.py` puts this stage's addition where stage 420's trainer asks for one.
- `detail426.py`: arm T's patterns and gate G5. `run426.py`: makes the patterns, trains; compares step 0 with F16's inside the run. `curve426.py`: gate G2 for one run.
- `job_train426.sh S|T`, `job_read426.sh` with `read426.py`; `go426.sh` sends each job once and refuses without the file APPROVED. `speed426.sh`, `send_speed426.sh`: the short rehearsal on the cluster's card.
- Rehearsal only: `world426.sh`, `det426.py`, `check_trainer426.sh` (G1), `mock426.sh` (training job), `world426r.py`, `trial426r.sh` (reading job), `test_go426.sh` (sending).

## Checked on 29 Dec 2026, on made-up data only
- **Reading job** (`trial.log`): stage 384's reading comes out again exactly. World "better" (S holds more signals): S HELPS, T can't tell, PILOT PASSES. World "level": PILOT DOES NOT PASS. A bias that rests on other readings: the job fails.
- **Sending** (`test_go.log`, a stand-in cluster): without APPROVED nothing is sent; each job once; one arm failed: the reading job still goes; both failed: it does not. `DRY=1` against the real cluster: every named file is the checked one (nothing copied or sent).
- **Training job** (`mock.log`; the first start of it in `mock_first.log`): both arms stopped and started again go on from the save and end well; a further start changes nothing. S with two parcels side by side, T with one (memory). Refused: step 0 off by .006, another setting, a missing evaluation, a loss that did not halve, a number that is not finite, a log without the addition's line, a used-up time limit, a changed file, an unknown arm. A wrong step 0 stops both runs before their first evaluation after it.
- The lab PC ran out of memory twice (about 09:21 and at 09:52 GMT) and the system stopped a rehearsal run: memory, not the program. An early try had two copies writing to one run, because the old processes had not been stopped (`timeout` starts a process group of its own); thrown away and repeated.
- **G1, the trainer** (`trainer.log`; first start in `trainer_first.log`): G1 PASSES, 11:09 GMT. With weight 0 both arms give F16's trainer's weights exactly at steps 10, 20, 30, and every evaluation from step 0; a killed and restarted run ends exactly as the unbroken one, both arms.

## Speed test on a V100 with the real scans, 29 Dec 2026, 11:10 to 11:26 GMT (`back/stage426_speed.log`; 937 s, .26 GPU hours)
- Step 0 of all 8 runs is F16's (0.0000 matched, 0.00000 loss apart). All 16 patterns found for both scan types in all four parcels; lowest r with scipy above .999999. Largest memory 22.7 of 32 GB, card in use 91%.
- Four runs side by side: S 1.10 s a step (steps 51 to 100), T .95 s, F16 .59 s in its own log. T's patterns take 461 s.
- 20,000 steps: S about 22,400 s (6.2 h), T about 19,850 s (5.5 h). With the speed test about 12.0 GPU hours, above the 11 approved. Both arms would also have hit their own hard stops (21,000 and 17,500 s) before the last step. The estimate before the test (S 5.4 h, T 4.2 h) was too low.
- By the rules nothing is sent. No APPROVED file. T was cut at 660 s as planned, so its export was not tried on the cluster; S's was not either (gate G2 stops a 200-step run first).

## Sent, 29 Dec 2026
- `AMENDMENT.md` (`amendment.sha256`), hours only: S 24,000 s, T 21,500 s, 13 GPU hours in all; Natalia, 11:30:55 GMT: "Yes, 13 hours at most". Limits tried again (`limits.log`): 50 s before the limit a start is refused, 100 s before it goes on. RULES.md unchanged.
- 11:33 GMT: `burden-s426-s` and `burden-s426-t`, each once, both on V100s. Step 0 of all 8 networks is F16's (0.0000, 0.00000). Expected ends: T about 17:10, S about 18:00; `burden-s426-read` follows by itself.
- The watcher runs on the lab PC (`wait.log`). If the PC goes down: `bash causal/stage426/go426.sh` (no arguments) goes on; it never sends a name that is in `submitted.txt`.
- Never point `job_train426.sh` at a new folder after a failure: a failed job needs a new yes.

## Result, read 29 Dec 2026, 18:03 GMT (`back/rule.txt`, `back/result.json`)
- T ended 17:04 (19,849 s), S 17:51 (22,684 s), both on their first start, no evictions. With the speed test 43,470 s, about 12.1 GPU hours of 13. Gates G1, G2, G3 and G6 pass; stage 384's readings repeat with distance 0.
- **Rule** (253 measures, families alike, both scans, 272 people; line .015, Y .0132; plain .236): **S .243, +.007 [-.003, +.017], can't tell. T .211, -.025 [-.034, -.016], no gain worth having. The pilot does not pass.**

Described only, difference from the plain copy P20 (both scans unless said):

| | S, small matches | T, fine-detail task |
|---|---|---|
| one scan | +.001 [-.008, +.011] | -.027 [-.036, -.019] |
| against the mean of the three plain copies | +.013 [+.006, +.020] | -.019 [-.029, -.011] |
| own parts | +.000 [-.005, +.006] | -.013 [-.018, -.007] |
| own parts, faintest third | -.011 [-.017, -.005] | -.013 [-.020, -.007] |
| hippocampus | +.002 [-.038, +.036] | -.040 [-.082, +.001] |
| 12 medial temporal | -.011 [-.035, +.013] | -.051 [-.082, -.024] |
| thickness | +.035 [+.015, +.054] | -.022 [-.043, -.002] |
| without thickness | -.002 [-.013, +.010] | -.026 [-.036, -.015] |
| lesion load | +.067 [+.032, +.103] | +.016 [-.023, +.056] |
| less bias, usual adjustment | +.009 [+.005, +.014] | -.011 [-.016, -.007] (more bias) |
| less bias, gentler adjustment | +.005 [-.002, +.012] | -.018 [-.026, -.011] (more bias) |
| memorising, drop on new people (plain .319) | .120 | .358 |
| own match on new people at the end (plain .954) | .874 | .800 (.827 at step 6,000) |
| directions in use, of 32 (plain 24.9) | 16.1 | 20.7 |

- S - T: +.032 [+.023, +.042], one scan +.028 [+.020, +.038]. S - plain by parcel: g03 +.003, g05 +.022, g09 +.027, g10 +.012.
- Both additions were learned, on new people too: S right .958 (training .981), T error .084 T1 and .081 FLAIR (saying nothing about .98).
- Reading: T was learned and still lowered the readings; it may take room in a 32-number code (not tested). S's thickness and lesion load are leads, chosen after looking; its faintest own parts are worse. This does not show that small matches cannot help parcels.
- Not run, needs new rules and Natalia's yes: more copies of S on these four parcels, about 6 GPU hours a copy.
- 29 Dec 2026, 18:14 GMT: the rehearsal folder `/data/natalia/stage426_trial` (14 GB, made-up data and copies of code) was cleared; its made-up scans were hard links, and stages 403 and 416 still have theirs. `world426.sh` builds it again.
