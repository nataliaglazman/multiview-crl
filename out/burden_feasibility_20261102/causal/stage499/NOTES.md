# Stage 499: do the 16 region networks still add to the new network in four other studies, at the same agreement?

**Status, 31 Dec 2026, 23:21 GMT: READ.** Rules frozen 23:06:59, run 23:07:09 to 23:20:30 inside `burden-s355-recount2`, all gates pass, RECOUNT AGREES (one value 2.1e-12, differences 1.6e-12), frozen files unchanged. Before that no real number of this stage existed. Prepared by a helper of session c307db05, which ended at its usage limit at about 22:18 GMT, after its last report; the main session reviewed the rules and every program, ran the unit tests again (19 of 19), checked the rules' table against the logs (`made_up/fix4.log`, `fix3.log`), added what the table left out and filled in "Expected".

## Result: THE PARCELS ADD SHARED DETAIL IN FOUR OTHER STUDIES TOO, AND ONE FIXED STEP IS ENOUGH

1,354 people of SABRE, EPAD, PREVENT-AD and POPPY, 146 volumes, three copies. Nothing was learned from these people but the readers.

| | T1-FLAIR agreement | reading | reader of the other scan type |
|---|---|---|---|
| usual network | .646 | .350 | .260 |
| new network | .673 | .377 | .283 |
| two copies of it, the fair control | .676 | .381 | .286 |
| its formula, no network | .675 | .380 | .287 |
| 16 parcels alone | .504 | .411 | .330 |
| new network with the parcels, as they are | .585 | .433 | .342 |
| **new network with the parcels, one fixed step from ADNI (the finished system)** | **.697** | **.417** | **.337** |

1. **At the same agreement: ADDS.** Usual reader +.041 [.037, .044] (copies +.043, +.039, +.040), other scan type's reader +.053 [.050, .056], SEEN. ADNI's step has to go .45 trips there.
2. **Over the new network alone: ADDS,** +.045 [.042, .048] and +.057 [.054, .060].
3. **The finished system: KEEPS THE AGREEMENT** (+.021 [.019, .023] over two copies) **and ADDS,** +.037 [.034, .040] and +.051 [.048, .054]. Its .65 trips were chosen on ADNI alone. The step costs .016 of the join's reading and brings .112 of agreement.

Described:
- **In each of the four studies** the finished system reads more than two copies of the new network: SABRE +.037, EPAD +.030, PREVENT-AD +.049, POPPY +.041, and agrees more (+.018 to +.028).
- **Against the usual network** +.068 [.063, .073] in reading and +.051 [.044, .057] in agreement. **Against the formula** +.038 [.034, .042] and +.022 [.019, .024]: this is where trained networks are ahead of the formula. The formula here has no regions of its own; on ADNI a region-by-region formula added only +.010 (stage 500).
- **Where it gains most** (finished system, usual reader): third ventricle +.068, brain stem +.054, cerebellum +.051, cortex +.044. Little or nothing sure: hippocampus +.010 [-.003, .025], lateral ventricles +.002 [-.003, .006].
- On ADNI's 272 the changed reader says SEEN, +.024 [.016, .032] (stage 492's, +.025).

**What it can't say.** The parcels see 1 mm scans, the new network 2 mm. On ADNI a whole-brain 1 mm network added as much for the usual reader (492), and 2 mm parcels came just short. So "regions or finer scans" stays open; the 1 mm copies of the new network (493, part 2) can answer it without further training. The people have been read in several stages. The volumes are FreeSurfer's.

**Expected against found:** the outcome had 72%; +.040 expected, +.041 found; trips .3 to .6, .45; agreement of the finished system .70, .697. The other scan type's reader gained more than I expected (+.030, found +.053).

## To run

1. Fill in "Expected" in `RULES.md`. Then, in this folder:
   `sha256sum RULES.md inputs499.sha256 score499.py recount499.py job499.sh start499.sh > frozen.sha256; date -u '+%F %T GMT' > frozen_at.txt`
2. `bash inside499.sh`: copies the frozen files, starts the job once inside `burden-s355-recount2` (16 processes, processors only), waits, and brings group results to `back/`. `again`: after JOB FAILED, once the cause is understood; finished pieces are kept. `watch`: only waits.
3. Order inside the job: checksums, the gate on ADNI's 272 people, the strength on ADNI's 431, the four studies, the second program. If the gate fails, the job ends there: the log says why, and no file about the four studies exists.

## Changed from the brief, and why

- **The other scan type's reader (half ii) got new settings.** Stage 492's reader breaks after a step in made-up data. What was wrong, the comparison and the choice are in `RULES.md`; the coordinator set the order of preference and asked for the gate on ADNI (31 Dec, 20:28 GMT).
- **The step is stage 492's own:** lines from the 1,121 training people, penalties from the 431 others. The brief said "from people no network was trained on". Both gave the same words in made-up data, and this one changes less against stage 492.
- **No step learned inside the four studies.** The brief wanted it only if ADNI's step failed on other scanners, and it didn't.
- P, U and E are not counted again by the second program (no word hangs on them; it saves about 3 minutes).

## Made-up data

- `world499.py`: 300 patterns, each seen by T1 and FLAIR partly alike, made like the known group numbers. Agreement on ADNI's 431 people: N+N' .70; N+P .53, along the trips .58 .63 .68 .74 .79 .84 (known on the 272: .64; .48, .54 .58 .63 .68 .74 .80). Training people are partly known by heart, as in the real codes (stage 474).
- **What it can't tell:** real codes may differ in ways that weren't thought of. Real codes haven't shown the fault at the strength that stage 492 used; there it is seen only at 2 and 4 trips.

## Files

`score499.py` first program (gate, strength, pieces, answer). `recount499.py` second program. `test499.py` unit tests. `world499.py` made-up people and codes. `trial499.sh` rehearsal: `new`, `words`, `spoil`. `job499.sh`, `start499.sh` run on the cluster, `inside499.sh` starts and fetches from here. `inputs499.sha256` the 60 input files, checksums taken read-only on the cluster. `env499.sh` paths on this PC.

## Rehearsals on made-up people (logs in `made_up/`)

- **The whole job, start to end** (`trial_shared_same.log`, 373 s): the gate on ADNI passes, the second program agrees (one value 1.9e-06, differences 2.0e-12). The word was NOTHING TO ADD although shared detail had been planted: +.003 and +.005 at the same agreement, a small world with a small gain. The helper's last report didn't say so. The rules now do.
- **Words in three worlds with a larger gain** (`trial_words_*.log`): all three right (ADDS where the detail is shared; NOTHING TO ADD where one scan type alone shows it, and where nothing is added).
- **Planted faults** (`trial_spoil.log`): all refused for the right reason.
- The rehearsed programs are byte for byte the frozen ones (for `words`, the trial script takes the second program out of the job, as it says).
- **The rules' table made again from the program kept here** (`readers499.py`, `readers499.txt`, 23:18, after the freeze, made-up data only, other draws): the same picture. Changed reader at the same agreement where all that the regions add is shared: +.038, +.059, +.073, +.021, +.011 and +.003 (T1 and FLAIR share much less); where one scan type alone shows it or nothing is added: always below 0. In the second set +.025 to +.132 (last +.003), else always below 0.
- **23:22** the rehearsal folder `/data/natalia/stage499_trial` (1.4 GB, made-up data, this stage's own) is deleted; its logs are in `made_up/`.
