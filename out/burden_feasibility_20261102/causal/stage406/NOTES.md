# Stage 406: contrastive against the autoencoder on six pairs of whole-brain networks

Asked and approved: Natalia, 28 Dec 2026, 15:48:31 GMT, "Run both tests" (quoted in `rules_frozen.md`). Rules, details, gates and what was known before: `rules_frozen.md` (frozen before any number; hash and time in `frozen_at.txt`).

The lead and the layer were first seen in stage 400 on the same 272 people, so this tests luck of one copy and the change from regions to whole brain, not luck of these people.

- `export406.py` + `job_export406.sh`: GPU, 30 networks (contrastive and autoencoder at the partner's step and at step 20,000, and their common start; six seeds).
- `read406.py` + `job_read406.sh`, `job_bias406.sh`: readings and words; bias only if question 1 holds.
- `recount406.py`: the second program. `go406.sh`: the watcher.
- Tests on made-up data: `run_test_export.sh`, `trial406r.sh`, `test_words406.py`.
- Files with one row a person stay in `adni/stage406/` on the cluster; group results in `back/`.

## Tests on made-up data (28 Dec, before the freeze)

- GPU program: averages against a second way (≤ 3.3e-08), 30 files, 18 saved codes and 6 starts come back; other people, a changed code, a checkpoint of another step, another start and a scan with a missing number each stop it at the named gate.
- Reading job on 430 made-up people, whole script: right words when only the contrastive 8 mm averages hold extra signals (HOLDS) and when both losses hold them (DOES NOT HOLD, and the bias job then refuses). Changed saved readings (.0002), changed saved bias (.0006), swapped people, a missing number and changed rules each stop it.
- Bias job: the first run found a slip in `biasresult` (a variable used before it was set); corrected, tested again on the same pieces before the freeze. The second program agrees on both jobs and refuses a number moved by 1e-6.
- The words at their thresholds: `test_words406.py`.

## Result, the reading (28 Dec 2026, 16:27 GMT; GPU 5 minutes, CPU 5): question 1 HOLDS, question 2 YES

`back/rule.txt`, `back/result.json`, `back/draws.npz`; counted again (`back/recount_reading.txt`, 1.5e-16). Gates: saved codes within 7e-06 of a unit's spread; the rebuilt starts give both trainers' step-0 match within 3e-08; stage 371's readings come back.

| layer (partner's step) | contrastive | autoencoder | untrained | lead |
|---|---|---|---|---|
| codes | .262 | .250 | .134 | +.013 [.000, .023] |
| last layer uncut | .287 | .223 | .184 | +.064 [.052, .076] |
| **8 mm averages** | .321 | .270 | .261 | **+.051 [.043, .061]**, pairs +.048 to +.060 |
| 4 mm averages | .315 | .285 | .284 | +.030 [.023, .039] |

- Step 20,000: the same words, +.052 [.044, .062]; codes +.020 [.006, .031].
- Question 2: the lead is .038 [.027, .054] larger at 8 mm than in the codes.
- Trained minus true starts at 8 mm: contrastive +.060 [.049, .072], autoencoder +.009 [-.004, .022] (can't be told from nothing). At 4 mm +.030 and +.000.
- Every group's lead at 8 mm is above 0, own parts of the 12 medial temporal measures +.018 [.007, .031].
- Untrained 8 mm averages (.261) read as well as contrastive's codes (.262): much of what an inner layer gives is there before training.
- A wider penalty grid changes nothing in the last layer.

**Limits.** The same 272 people as in stage 400. One encoder and decoder design: this shows what the two losses leave in the layers here, not that no autoencoder could do it.

## The bias job stopped at gate B1 (28 Dec, 16:50 GMT); no bias result read

See `amendment1.md`; the check's distances: `back/diagnose/diagnose.py`. A last-step-only job is prepared and tested on made-up data (`read406b.py`, `job_biasresult406.sh`, `trial406c.sh`), not sent.

**Amendment 1, written 2026-12-28 17:14:13 GMT before sending** (`amendment1.md`, sha256 660c7dbddf7ba365c89adb244e94ff052e57309faaa43cea9e383dea5c1beaa1). B1 failed at 7.0e-04 against 5e-4: 7 of 759,759 values, one measure (ST112SV) in one run, in resamples only; over all the new people 1.5e-04. The check becomes stage 384's own, over all the new people, same line: I had coded a stricter one. This changes a check after it failed. No bias of any arm and no comparison had been seen. Natalia approved it at 17:13:51 GMT ("Correct the check and finish").

## Result, the bias (28 Dec 2026, 17:14 GMT): LESS BIAS

`back/bias.txt`, `back/bias.json`, `back/bias_draws.npz`; counted again (1.9e-16). **Check B1 was changed after it had failed** (amendment 1): over all the new people 1.5e-04 (decides, line 5e-4), over every resample 7.0e-04.

Bias left, share of the .633 with nothing adjusted; contrastive less by, line .02:

| | contrastive | autoencoder | less by | pairs | word |
|---|---|---|---|---|---|
| 8 mm, gentler (decides) | .373 (59%) | .406 (64%) | **.034 [.029, .039]** | 6 of 6 | LESS BIAS |
| 8 mm, usual | .453 (72%) | .478 (75%) | .025 [.021, .029] | 6 of 6 | LESS BIAS |
| codes, gentler | .430 (68%) | .432 (68%) | .001 [-.006, .008] | 4 of 6 | NO GAIN WORTH HAVING |
| codes, usual | .481 (76%) | .488 (77%) | .007 [.002, .012] | 6 of 6 | NO GAIN WORTH HAVING |

- At 8 mm every group is above 0 with both adjustments. In the codes (gentler) only hippocampus volume and ventricles are.
- Same scale as stage 384 (gentler): 16 region codes .377, SimCLR .341; no interval on these differences.
- Untrained networks were not in this job.
