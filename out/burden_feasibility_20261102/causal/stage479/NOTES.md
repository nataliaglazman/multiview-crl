# Stage 479: notes

- **Approved.** Natalia, 30 Dec 2026, 18:30 GMT: "Run all four", on the question "Shall I run all four: experiment 2 on the lab PC; one GPU export of at most an hour and one scoring job on the cluster for experiment 3; one processor job on the cluster for experiment 4; and for experiment 1 a processor job that checks the targets, at most ten training runs on the cluster (12 GPU hours at most), and the processor jobs that read them?". For this stage: one GPU export of at most an hour and one scoring job on the cluster. The rules (`RULES.md`, checksum in `written_at.txt`) are frozen from here on.
- **Frozen before anything is sent (30 Dec, 19:38 GMT; `frozen.sha256`, 17 files).** Rehearsed first, on made-up data only:
  - **Export,** random networks and noise scans on the PC's card: the codes, as they are and after NP, belong to the right people, scans and networks (at most 2.2e-05 of a unit's spread from codes made a second way, one scan at a time, NP's directions by another solver). It stops on another projection (E4), on another copy's weights (E3) and on scans of other rows (E5). The PC's newer card rounds convolutions more coarsely by default (TF32: 3e-3 of a unit's spread); that is switched off in the program. V100s have no such mode: stages 460 and 463 came back within 5.6e-06.
  - **Scoring,** the job itself on 450 made-up people in three worlds. LD holds more: HOLDS, NOTHING LOST, OUT, LEAD, "the repair holds". LD holds no more: DOES NOT HOLD, NOTHING LOST, OUT, LEVEL. NP costs signals and leaves the change in: HOLDS, COSTS READING, NOT OUT. Both second programs agree each time. It stops on a changed input, a changed program, a saved reading .002 off and a change's reading .01 off.
  - All 56 inputs on the cluster have the listed checksums.
- **The first export stopped at its own check E2 after 16 seconds (30 Dec, 19:38 GMT), before any scan was opened. The check was wrong, not the people.** It counted a person by number alone; stage 463's check, which `RULES.md` asks for, counts study and number. Counted on the login node (counts only): 1,354 different people, the list that stage 425 read, nobody from ADNI's 1,552; 19 numbers are used in two studies each, by different people. Corrected in `export479.py` (one line; the first version is `export479_first.py`). `RULES.md` says that a job may be sent again after a crash, not after a stop by a check. **So it is not sent again without Natalia's yes.**
- **Corrected and frozen again (30 Dec, 19:43 GMT); only `export479.py` differs.** The export's rehearsal was run again in full with two studies sharing a number: it passes; it stops when a person is listed twice, when one is from ADNI, and in the three earlier cases. `go479b.sh` sends the export again and then the scoring job, and refuses to start until Natalia's yes stands here ("Approved again").
- **Approved again.** Natalia, 30 Dec 2026, 19:45 GMT: "Send it again", on the question "Send experiment 3's export to the cluster again, with the corrected check?", with the words "A yes covers one graphics card for at most an hour in total, then the scoring job you already approved." The first start's seconds count.
- **Export done (30 Dec, 19:48 GMT, 2.5 minutes of one V100, `back/export.log`).** E1 to E6 pass: 1,354 people (SABRE 708, EPAD 351, PREVENT-AD 230, POPPY 65); ADNI's 1,552 people get their saved codes back exactly; NP gives stage 418's cleaned codes within 2.3e-05. The scoring job was sent at 19:48 GMT.

## Result (opened 30 Dec 2026, 20:33 GMT, after both second programs agreed on the readings, the changes and every word)

**THE REPAIR HOLDS IN OTHER STUDIES.** 1,354 people of four studies, three copies, 2 mm, mean R2 of 146 volumes; NP was learned on ADNI's training people only. Checks pass; largest distance between the programs 8e-13. The volumes' bias (described only) ended at 20:37 GMT; its second program agrees too.

| Question | Numbers | Word |
|---|---|---|
| 1. LD after NP, minus the usual network | .406 against .350: +.056 [.051, .062]; copies +.052, +.060, +.057 | HOLDS |
| in each study | SABRE +.059 [.053, .066], EPAD +.051 [.039, .062], PREVENT-AD +.067 [.055, .080], POPPY +.056 [.037, .088] | "in each study" may be said |
| 2. LD after NP, minus LD | −.0013 [−.0024, −.0002] | NOTHING LOST |
| 3. brightness, LD after NP against the usual network | .348 against .616: −.269 [−.304, −.237]; position .136 against .368 | OUT |
| 4. LD after NP, contrastive minus autoencoder | .4059 against .3995: +.006 [.004, .009] | SMALL LEAD |

| Network | volumes | on moved scans | with changed brightness | brightness read | position read |
|---|---|---|---|---|---|
| usual | .350 | .332 | .343 | .616 | .368 |
| usual, NP | .347 | .330 | .345 | .204 | .095 |
| LD | .407 | .344 | .397 | .793 | .686 |
| **LD, NP** | **.406** | .337 | .402 | .348 | .136 |
| RC, other scan | .391 | .375 | .378 | .704 | .172 |
| RC, other scan, NP | .390 | .373 | .385 | .298 | .171 |
| RC, own scan | .421 | .406 | .407 | .777 | .174 |
| RC, own scan, NP | .420 | .403 | .415 | .306 | .161 |
| autoencoder + LD | .400 | .322 | .390 | .782 | .720 |
| autoencoder + LD, NP | .400 | .326 | .395 | .342 | .124 |

- **The word OUT means "clearly less than in the usual network", not "gone".** NP takes out less here than on ADNI: brightness .35 against .04 to .07 there. The usual network after NP is lower still (.20).
- **The study can still be told from the code,** more easily with LD (T1 .92, FLAIR .87, before and after NP) than with the usual network (.87, .79). NP does not take out scanners or studies.
- **RC does not lose on moved scans, LD does** (described): in the other studies .421 to .406 (own scan) and .391 to .375 (other scan), LD .407 to .344, usual .350 to .332. The same on ADNI's 272 (stage 478): RC .310 and .299, LD .235, usual .257.
- LD after NP lies between the two kinds of small matches (described): −.014 [−.018, −.010] against the own-scan kind, +.016 [.012, .020] against the other-scan kind.
- Expected: HOLDS (92%), NOTHING LOST (90%), OUT (85%), a lead of ours in question 4 (65%): all came out. More brightness is left than I expected ("a little more than on ADNI").
- **For the paper:** `stage477/proposed-text-477-480.md`.

**Bias left in the 146 volumes after adjusting for the code** (described, no rule; nothing adjusted .656; lower is better):

| Network | gentler adjustment | usual adjustment | volumes whose bias is at least halved (gentler) |
|---|---|---|---|
| usual | .397 | .454 | 24 of 146 |
| LD, NP | .338 | .431 | 42 |
| autoencoder + LD, NP | .337 | .438 | 44 |
| RC, other scan, NP | .351 | .437 | 38 |
| RC, own scan, NP | .332 | .420 | 45 |

LD after NP leaves less than the usual network by .059 [.056, .063] (gentler) and .023 [.020, .026] (usual). NP itself changes at most .002. Against the autoencoder with LD: level with the gentler adjustment (−.001 [−.003, .001]), .007 [.006, .008] less bias with the usual one.
