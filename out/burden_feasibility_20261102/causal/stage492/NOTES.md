# Stage 492: what do the 16 region networks add to the new network?

**Status: READ, 31 Dec 2026, 16:49 GMT. PARCELS ADD SHARED DETAIL; the new network HOLDS in four other studies.** Rules frozen 16:19:47 GMT, before any number; all gates pass; the second program agrees within 5e-5 and in every word. Prepared by a fork of session c307db05, reviewed, frozen and started by the main session. Rules, words and gates: `RULES.md`. How one network could learn it: `integrate.md`.

## Part A: 272 new ADNI people, three copies (`back/a/answer.txt`)

| | agreement | reading | the other scan type's reader | own parts | faintest third |
|---|---|---|---|---|---|
| new network, its answers (N) | .641 | .306 | .283 | .136 | .091 |
| 16 regions, 1 mm (P) | .378 | .315 | .297 | .153 | .121 |
| 16 regions, 2 mm (Q) | .422 | .304 | .278 | .146 | .114 |
| whole brain, 1 mm, small matches (W) | .474 | .330 | .273 | .143 | .093 |
| usual network (U) | .605 | .266 | .250 | .112 | .075 |
| N, two copies (the fair control) | .644 | .307 | .285 | .137 | .094 |
| **N + P** | .483 | **.333** | **.313** | .166 | .129 |
| N + Q | .501 | .327 | .301 | .161 | .122 |
| N + W | .553 | .340 | .302 | .157 | .107 |

At the same agreement (.644), against two copies of the new network:

| question | usual reader | the other scan type's reader | word |
|---|---|---|---|
| **2b. regions at 1 mm (main)** | **+.019 [.011, .027]** | **+.025 [.017, .033]**, SEEN | **ADDS** |
| 2a. regions at 2 mm, like for like | +.013 [.006, .019] | +.015 [.008, .021], SEEN | CAN'T TELL (just under the line) |
| 2c. 1 mm regions against 2 mm regions | +.006 [-.002, .013] | +.011 [.005, .018], SEEN | NOTHING TO ADD |
| 4. the other way round: does N add to P? | +.013 [.004, .021] | +.007 [-.002, .015] | CAN'T TELL |
| *W in place of P (described)* | +.027 [.021, .034] | +.016 [.009, .024] | |

- **What follows: PARCELS ADD SHARED DETAIL, TRAIN ONE NETWORK WITH IT** (nothing is trained before Natalia decides). Where it comes from: REGIONS OR FINER SCANS, CAN'T TELL.
- **Joining costs agreement** (.483 against .644). After about two thirds of a trip of stage 474's step it is back at .644 and still reads .326 against .307.
- **Not only regions do this** (plain explanation 1): a whole-brain 1 mm network of another recipe adds as much with the usual reader. What the regions add is different: more of it works from one scan type to the other (+.025 against +.016), and it is the faintest detail (faintest third +.029 against +.007). W adds thickness (+.048) and lesion load (+.053).
- **Low agreement doesn't mean little shared.** P agrees worst as it is (.378) but is the best single code for the other scan type's reader (.297). Its weakly shared numbers are as loud as the rest, which the new network's answers avoid.
- **Expected against found:** right: 2b ADDS, 2a smaller, 2c nothing, 3 ADDS, W adds at least as much. Wrong: I expected P and Q to agree like the usual network (.58 to .66) and the join to keep its agreement within .02.

## Part B: 1,354 people of four other studies, 146 volumes, as they are (`back/b/answer.txt`)

| | agreement | reading |
|---|---|---|
| usual network (U) | .646 | .350 |
| **new network, its answers (N)** | **.673** | **.377** |
| the numbers N is asked for, by formula, no network (E) | .675 | .380 |
| N, two copies | .676 | .381 |
| 16 regions, 1 mm (P) | .504 | .411 |
| P, two copies | .505 | .422 |
| **N + P** | .585 | **.433** |

- **5. N minus U: HOLDS,** +.027 [.022, .033], every copy, ahead in each of the four studies (.019 to .036). Agreement +.026 [.019, .034] too. Worse in one place: cerebellum -.041 [-.063, -.021]; third ventricle -.022 [-.046, .002]. Most gained: temporal horns +.086, brain stem +.062.
- **6. N+P minus N+N': ADDS,** +.052 [.049, .056], every copy and study. Agreement -.091 [-.094, -.088].
- **The network does no better than the formula here either** (described): N minus E -.003 [-.005, -.001] in reading, -.003 [-.005, -.000] in agreement. I had expected the network to agree better on other scanners. Still open: repeat scans and movement; graphs (stage 495, CAN'T TELL).
- **The paper may now say "in four other studies"** of the new network's lead and of what the parcels add as they are. Not of the parcels at the same agreement: that wasn't tested there.

## To run

1. Fill in "Expected" in `RULES.md`. Then, in this folder:
   `sha256sum RULES.md inputs492.sha256 inputs492b.sha256 netlist.py score492.py recount492.py other492.py recount492b.py export463.py score463.py recount463.py job492.sh job492b.sh start492.sh > frozen.sha256; date -u '+%F %T GMT' > frozen_at.txt`
2. `bash inside492.sh a` (272 ADNI people), then `bash inside492.sh b` (1,354 people of four other studies). Each starts once inside `burden-s355-recount2`, waits, and brings group results to `back/a` and `back/b`. `again`: after JOB FAILED, once the cause is understood. `watch`: only waits.
3. Not both at once: each takes all 16 processors.

## Changed from the brief, and why

- **Question 2 has a second half: the other scan type's reader.** The first rehearsal gave the wrong word. In a made-up world where all that the regions add is specific to one scan type, N+P read .206 more than N+N' *at the same agreement*. The step makes such detail quieter, and the reader hears it all the same. A reader that learned on T1 and is used on FLAIR (and the other way round) can't be fooled like that. ADDS now needs both halves; the second asks for half the line (.0075), because it also loses by scan-specific detail, and because "above 0" alone was met by a code that was only less noisy. The older stages' "reads more at the same agreement" stays true as a comparison, but doesn't show by itself that detail is shared. The new network's own lead over the usual one does hold with the second reader (stage 487, as they are: .283 against .250).
- **P and Q both at their own stopping steps** (the joined files), not Q at step 20,000: so P and Q differ in the scans and the moves only.
- **NOTHING TO ADD is stricter** than stage 487's: the interval's top must be below .015, not .03. Else +.012 [.006, .018] would be called nothing.
- **Added:** question 2c (N+P minus N+Q), because "P adds, Q doesn't" isn't yet a difference; S (2 mm regions with P's small moves, seed 42) as described; a check that row i is the same person in every code.
- **One fixed turn after joining,** because the scoring brings every number to one spread and would undo the blocks' equal weights. How the numbers are turned moves agreement by up to .003 and reading by .0005.
- **Agreement inside the four studies** needs its own way to choose the penalty (each person counts in the study mean): stage 474's gave nonsense there. Checked against brute force in `test492.py`.
- **E in part B** (the coordinator's wish): made by formula, described only, left out by itself if its check fails.

## Rehearsal (made-up people and codes, `trial492.sh`, `world492.py`)

**The main words in five worlds** (the nine joins of question 2, 560 training and 136 new people; `world492.py ... words`):

| world: what the regions hold beyond N | same agreement, usual reader (2b) | the other scan type's reader (2b) | what follows |
|---|---|---|---|
| shared detail | +.240 | +.242 | PARCELS ADD SHARED DETAIL; at 2 mm too: right |
| shared detail, 1 mm regions only | +.240 | +.242 | the same; not seen at 2 mm: right |
| half shared, half of one scan type only | +.200 | +.081 | PARCELS ADD SHARED DETAIL; at 2 mm too: right |
| detail of one scan type only | +.211 | -.078 | PARCELS ADD, BUT NOT WHERE THE SCANS AGREE: right (wrong before the second half was there) |
| nothing | +.004 | +.007 | NOTHING TO ADD: right |

**Both jobs from start to end** with the final programs (half shared world, small, 8 processes): right words, both recounts agree (largest distance in one value 2.0e-04), part A 14 minutes, part B 1.6 minutes. Part B also at the study's size: agrees, 6 minutes. Part A at the study's size: its first step and the first 26 pieces only, stopped by me because of the time.

**Planted faults:** all 16 dealt with as they should be: a changed program; a changed input; people in another order; rows exchanged under the right names (parts A and B); one code for both scan types; one network twice; another copy's weights; old readings that differ (usual reader, second reader, part B); a piece of the first program that differs (both readers); regions in another order; E's formula changed (E is left out, the rest goes on); test settings in a real run. T1 and FLAIR exchanged in the new people's codes is caught in the export only.

**The export** (random networks, noise scans, processors): the right people, scans and networks; a wrong step, another copy's weights, T1 and FLAIR networks exchanged and a 1 mm scan are refused.

Found and mended before freezing: the wrong word above; the two programs turned N's answers differently inside a join; agreement inside studies; the export took stage 463's list of networks (Python looks in the script's own folder first, hence the unchanged copies of stage 463's three programs here); the check of modules in `job492b.sh` opened a file that did not exist yet.

## Measured

All on the lab PC with one thread a process; the cluster's processors were about as fast in stage 493.

| | measured at the study's size | on 16 processes |
|---|---|---|
| **Part A** | a join with its seven trips: first program 7 minutes, second 9; a code alone 1.6 and 1.3 minutes. 34 codes in the first, 18 in the second: about 16,400 processor-seconds | **18 to 20 minutes** |
| **Part B, scoring** | the whole job without the export: 6 minutes on 8 processes | 3 to 4 minutes |
| **Part B, export** | .025 s a scan and network on one thread, about 9,100 passes; reading the scans from the disk is not measured | 2 to 4 minutes |
| **E** | .06 s a scan on 7 threads, 2,748 scans | about 2 minutes |
| **Part B, all** | | **8 to 10 minutes** |

The second reader costs half of part A's time. Memory: 1.2 GB a process.

- **Processor against graphics card** (new network's weights, 32 made-up scans, both full precision): at most 7.5e-06 of a number's spread. The gate asks for .001. Half precision would be 7e-03 off; the saved codes were made in full precision (stage 463 got ADNI's back within 4.8e-06).
- Programs and inputs on the cluster: all checksums compared read-only on 31 Dec 2026 (62 input files, 13 shared programs, the frozen lists of stages 476, 481, 486, 487 and 418): as here.

Logs of the rehearsals: `/data/natalia/stage492_trial/` (`small.log`, `spoil.log`, `full_b.log`, `export.log`, `quick/*.log`).

## Files

| | |
|---|---|
| `score492.py`, `recount492.py` | part A; the second program shares no code with the first |
| `other492.py`, `recount492b.py` | part B |
| `netlist.py`, `export463.py`, `score463.py`, `recount463.py` | the export for part B: stage 463's programs unchanged, with this stage's list |
| `job492.sh`, `job492b.sh`, `start492.sh`, `inside492.sh` | the two jobs, how they start in the idle job, how results come back |
| `inputs492.sha256`, `inputs492b.sha256` | checksums of every file that is read |
| `test492.py`, `test_export463.py`, `reports.json` | unit tests; export rehearsal |
| `world492.py`, `trial492.sh`, `env492.sh` | made-up worlds, rehearsal of the jobs, planted faults |
