# Stage 504: do the 16 region networks still add when the whole-brain network sees the same 1 mm scans?

By Claude session c307db05 (project chat), 1 Jan 2027. Rules, words and gates: `RULES.md` (time of freezing in `frozen_at.txt`).

**Status: run and recounted, 1 Jan 2027, 09:02 GMT. All gates pass.**

**In one line:** the regions still add to the whole-brain network when it sees the same 1 mm scans, clearly in four other studies, too little to call on ADNI's 272 people. One network trained with many small matches does as well as the 16 regions for the usual reader, which learns from both scan types, but not for a reader that learns on one scan type and is used on the other. 1 mm itself gives little, and next to the regions nothing. **The finished system stays as it is: the 2 mm network, the 16 regions, .65 trips.**

## How it is run

1. `bash trial504.sh new WORK WORLD` and `bash trial504.sh spoil WORK`: the whole job on made-up people on the lab PC, then planted faults. Base: a finished rehearsal of stage 499 (`bash ../stage499/trial499.sh new BASE shared same`). `export/test_export463.py FOLDER` rehearses the export by itself.
2. `bash inside504.sh`: copies the frozen files, starts the job once inside `burden-s355-recount2` (16 processes, processors only), waits, and brings group results to `back/`. `again`: after JOB FAILED, once the cause is understood; finished pieces are kept. `watch`: only waits.

Per-person files stay on the cluster in `adni/stage504`: `a` (ADNI, laid out as stage 492's folder), `b` (four studies, as stage 492b's; the new codes of the 1 mm networks are `b/codes/f{42,1,2}.npz`), `local/pieces`.

## Files

| file | what it is |
|---|---|
| `RULES.md` | rules, words, gates, expectations |
| `score504.py` | codes, both readers, the fixed strength, comparisons and words; it calls the programs of stages 492 and 499 as they are |
| `recount504.py` | the second program: everything that has a word, from the networks' own files |
| `export/` | stage 463's export program as it is, with this stage's list of networks; its rehearsal |
| `job504.sh`, `start504.sh`, `inside504.sh` | the job; its start inside the running cluster job; copy, start, wait, fetch |
| `inputs504.sha256` | checksums of the 118 input files (taken 1 Jan 2027, 06:58 GMT, before any number of the stage) |
| `world504.py`, `trial504.sh`, `test504.py`, `env504.sh`, `frozen.list` | made-up people, rehearsal, unit tests |
| `made_up/` | the rehearsals' logs |
| `tables504.py` | prints the tables below from `back/answer.json` |
| `back/` | the group results that came back |

## Log (GMT, 1 Jan 2027)

- **06:38** Natalia's yes ("Sure"). Shortly after: "I feel like 1mm should be better than it is"; answered before the rules were written, with what stages 243 to 247, 330, 333, 422 and 493 say.
- **06:49** rules written; **06:58** checksums of the inputs taken.
- **07:22** first rehearsal stopped at a check of the first program: two readers that should have met the same codes differed by up to 1.3e-07 (MP42) after the smallest step. Cause: a join has more numbers than there are people to learn the step from, so some directions have no correlation at all, and .1 trips (a correlation of 1e-17 to the power of .2) lets rounding in them through. Tried with made-up codes of 868 numbers: 560 people, 309 such directions, 6e-05 of a number's size at .1 trips and 2e-08 at .25; 1,103 people, none and 2e-14.
- **07:28** the second program keeps its finished pieces, as the first one does.
- **07:51** the world "takes" stopped there again at the looser 1e-05. Largest gap in two worlds: 2.8e-05 at .1 trips, 1.6e-11 at .25, below 2e-13 otherwise. Both programs now allow 1e-04 at .1 trips (as the rules do for what was scored before) and 1e-08 elsewhere. **It can occur in the study too:** for ADNI's 272 people the step is learned on the 710 training people with measures, fewer than the 868 numbers of a join. In stage 499 (N+P, 804 numbers) both readers were equal to the last digit, because they ran on the same machine. No real number existed.
- **07:53** the world "takes" (M's network holds all of the regions' detail) said that the regions still add, +.034 [+.029, +.040], where I had planted "nothing to add". The programs are right and the plan of the world was wrong: M's 512 numbers hold as much of the detail as the regions' (.252 and .251 of its variance found in new people; the usual network -.005), but the 356 answers that are scored pass on a part only (M reads .169, the regions .259). Written into the rules as plain explanation 7, before freezing: ADDS says that the joined code serves a reader better, not that M's network lacks the detail. A world "none", where the regions hold no more than the other networks, now tries NOTHING TO ADD.
- **08:06** the second program finished the first world: every word the same, all differences and intervals within 7.4e-07, and RECOUNT DIFFERS, because its own two readers were further apart than allowed. Largest gaps: 2e-04 at .1 trips, 1e-05 at .25, 1e-11 at .5, 2e-16 at 0 trips and from one trip on. The same cause as at 07:22, larger because this program takes the power of the squared correlations (1e-17 to the power of .1 is .02). One value differed from the first program's by 2.9e-04 (M+P, copy 1, .1 trips; .002 allowed). The check asks whether both readers met the same codes, and 0 and whole trips answer that at 1e-08. **Both programs now allow .002, the rules' limit for one value, below one trip and 1e-08 elsewhere.** It replaces the limits of 07:51. No real number existed.
- **08:09** the whole path again with the final programs on the world "regions": RECOUNT AGREES (differences and intervals within 7.4e-07). **08:10** all 14 planted faults refused for the right reason, with the final programs.
- **08:10:44** read-only look at the cluster: seven frozen lists and 13 older programs unchanged, all 118 inputs unchanged, the job up. **08:11:01** rules and programs frozen. **08:11:08** the real run started in `burden-s355-recount2`.
- **09:02:04** JOB DONE after 51 minutes (export 4, scoring 23, second program 24), RECOUNT AGREES: every word; single values within 2.4e-05, differences and intervals within 9.4e-06. What was scored before comes back within 3.5e-14; exchanged people read -.003 and -.002. Nothing was read before that.

## Rehearsals on made-up people (776 and 450 people; logs in `/data/natalia/stage504_trial`, copied to `made_up/`)

| world | question 1 | 2a | 2b |
|---|---|---|---|
| regions: only the regions hold the detail | CAN'T TELL, +.0146 [.0098, .0189]: planted ADDS, lies at the bar of .015 | ADDS, right | ADDS, right |
| close: the small matches hold it too | the same | ADDS, right | NOTHING TO ADD, right |
| any: every other 1 mm network holds it too | the same | NOTHING TO ADD, right, -.002 [-.009, +.004] | NOTHING TO ADD, right, -.005 [-.013, +.001] |
| none: the regions hold no more than the others | NOTHING TO ADD, right, +.002 [+.000, +.003] | NOTHING TO ADD, right, -.001 [-.002, +.000] | NOTHING TO ADD, right, .000 [-.001, +.001] |
| takes: M's 512 numbers hold it, its answers pass on a part | ADDS, +.034 (see 07:53; no right word) | | |

## Results

| | agreement | reading | the other scan type's reader | ADNI: agreement | reading | the other scan type's reader |
|---|---|---|---|---|---|---|
| M, new network, 1 mm | .674 | .384 | .291 | see above | see above | see above |
| N, new network, 2 mm | .673 | .377 | .283 | see above | see above | see above |
| **M+P** | .580 | .434 | .345 | .478 | .337 | .318 |
| M+M' | .677 | .388 | .293 | .643 | .319 | .298 |
| M+C | .676 | .395 | .302 | .624 | .318 | .298 |
| M+W | .602 | .426 | .301 | .548 | .344 | .308 |
| finished system, M+P, 0.73 trips | .697 | .418 | .340 | | | |

| at the same agreement | usual reader | the other scan type's reader | word |
|---|---|---|---|
| 1. M+P minus M+M', four studies | +.034 [.031, .038] | +.048 [.046, .051] | **ADDS** |
| 1. the same, ADNI's 272 | +.012 [.005, .018] | +.017 [.010, .024] | **CAN'T TELL** |
| 2a. M+P minus M+C, four studies | +.027 [.023, .031] | +.040 [.036, .044] | **ADDS** |
| 2a. ADNI | +.013 [.005, .022] | +.018 [.010, .026] | **CAN'T TELL** |
| 2b. M+P minus M+W, four studies | +.007 [.003, .011] | +.045 [.041, .049] | **NOTHING TO ADD** |
| 2b. ADNI | -.008 [-.015, -.002] | +.009 [.004, .014] | **NOTHING TO ADD** |
| 3. finished systems, 1 mm minus 2 mm, as they are | +.001 [-.001, .003] | +.002 [.001, .003] | **NOTHING TO ADD**; agreement -.000 [-.002, .001], **KEEPS THE AGREEMENT** |
| 4. M minus N, four studies | +.008 [.005, .011] | +.009 [.007, .010] | **NOT MORE** |
| described: M+C minus M+M' | +.007 [.002, .012] | +.008 [.005, .012] | |
| described: M+W minus M+M' | +.027 [.024, .030] | +.008 [.004, .011] | |
| described: M+P minus N+P | +.001 [-.000, .002] | +.003 [.002, .004] | |
| described: M+C minus M+M', ADNI | -.003 [-.010, .003] | -.001 [-.006, .004] | |
| described: M+W minus M+M', ADNI | +.019 [.013, .025] | +.009 [.002, .017] | |
| described: M+B minus M+P, ADNI, seed 42 | +.001 [-.002, .005] | +.000 [-.003, .003] | |

(M, N and C on ADNI as they are: agreement .641, .641, .639; reading .316, .306, .269.)

**Words:** THE REGIONS STILL ADD BESIDE THE 1 MM NETWORK, IN FOUR OTHER STUDIES. SMALL MATCHES ADD AS MUCH AS REGIONS. THE 2 MM NETWORK STAYS IN THE FINISHED SYSTEM. Question 4: NOT MORE.

### What it means

1. **Regions or finer scans (left open by stages 492 and 499)? Regions.** With the same 1 mm scans the whole-brain network takes over only a small part of what they add: .006 [.005, .008] of .041 in the four studies, about .007 of .019 on ADNI. Regions trained on scans blurred to 2 mm detail add as much as on sharp ones (beside N +.002 [-.002, .006], beside M +.001; ADNI, one copy). The gain holds in every study by itself (+.028 to +.042).
2. **Looking closely counts, not the separate networks.** One whole-brain network with 256 small matches (W) in the regions' place: for the usual reader the regions are only +.007 [.003, .011] ahead in the four studies and .008 behind on ADNI. **But that word looks at the usual reader alone.** Taken to the other scan type, a reader does better with the regions by +.045 [.041, .049] (ADNI +.009 [.004, .014]). By themselves both read much (regions .411, W .402), but for that reader W falls to .255 and the regions only to .330. So much of W's detail is not written the same way in T1 and FLAIR. For a code of shared content the regions stay the better partner; if the reader can learn from both scan types, W is the cheaper one (1 network, not 16). Described, no word.
3. **1 mm against 2 mm:** small, real, the same everywhere. Four studies +.008 [.005, .011], ADNI +.011 [.007, .015], every copy and every study above 0, under the bar of .015. By kind of measure on ADNI: thickness +.016 [.007, .025], area +.013, cortical volume +.010, volumes inside the brain +.003 [-.002, .009], hippocampus -.001 [-.016, .015], ventricles -.013 [-.022, -.006]; in the four studies the third ventricle -.047 [-.063, -.031] and the fourth -.018 [-.025, -.011]. Beside the regions nothing is left of it: the two finished systems are equal (+.001 [-.001, .003], agreement -.000).
4. **ADNI: CAN'T TELL,** +.012 [.005, .018], every copy above 0. Named before the results (explanation 5): N+P gained .019 there, and the 1 mm network takes over a third.

### Against what was expected

Right: question 1 in both sets, 2a, 2b, 3, 4, and most of the values (M .674 and .384; expected .675 and .386). Wrong: surface area gained second most from 1 mm, not least; the step needed .73 trips, not .6. Not expected at all: the ventricles lose at 1 mm.

### Limits

Those in the rules. Blurred regions: one copy, ADNI only. P has 16 networks and W one; "small matches add as much" is about the usual reader. The four studies' measures are volumes, so the gain in thickness could not be checked there.
