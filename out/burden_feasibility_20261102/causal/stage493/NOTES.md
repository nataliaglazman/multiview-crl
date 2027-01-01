# Stage 493: does the new network gain from 1 mm scans?

By Claude session c307db05 (project chat), 31 Dec 2026. Rules, words and gates: `RULES.md` (frozen 15:05:23 GMT, before any number was made from real scans).

**Status: part 1 READ, 31 Dec 2026, 15:14 GMT: NOT MORE by the rule, a small, real gain below the bar. Part 2 (three trainings, after Natalia's yes) READ, 1 Jan 2027, 05:41 GMT: IT HOLDS AT 1 MM, THE 2 MM NETWORK STAYS (below, "Part 2").** All gates pass; the second programs agree.

> **Correction, 1 Jan 2027, 07:03 GMT (Claude session c307db05).** `RULES.md` is wrong in two places, and is frozen, so the correction stands here. "Limits known now" says that many FLAIR scans have 5 mm slices, and "Expected" gives FLAIR's thick slices as the reason for a small gain. **All 1,552 ADNI people have a 3D sagittal FLAIR** (stage 144, line 105), and stage 245 saw no thick slices. No number, word or gate used the statement. What stands: detail that is only visible at 1 mm is rarely shown by both scan types (stage 247: in FLAIR it carries almost nothing), but not because of thick slices.

## Part 1: the result (`back/check.txt`, 272 new people)

| what is asked, made from the 1 mm scans | shared in people left out | numbers kept | agreement | reading | own parts | faintest third |
|---|---|---|---|---|---|---|
| A, as at 2 mm | 168.5 | 293 | .648 | .310 | .140 | .096 |
| B, finest filters added | 178.9 | 316 | .637 | .318 | .146 | .102 |
| C, averaged over half the distance, added | 181.1 | 333 | .657 | .311 | .139 | .092 |
| **D, both added** | 190.5 | 356 | **.651** | **.318** | .143 | .097 |
| *asked for at 2 mm, from the 2 mm scans (481)* | | 292 | .645 | .308 | .139 | .094 |
| *new network's answers, 2 mm (486)* | | 292 | .641 | .307 | .136 | .091 |
| *usual contrastive, 1 mm (276, seed 42)* | | 512 | .644 | .276 | .115 | .074 |
| *usual contrastive, 2 mm (333, seed 42)* | | 512 | .599 | .268 | .117 | .082 |

At the same agreement, reading:

- **1. D against A: +.009 [+.005, +.012], NOT MORE.** The interval is above 0, so the gain is real, but it is below the bar of .015 set beforehand.
- **2. D against C: +.006 [+.004, +.009], ADDS.** That small gain does come from the 1 mm scans.
- Described: B against A +.007 [+.004, +.011]; C against A +.002 [-.001, +.005]. So the four finest filters bring the gain; averaging less brings none. In the faintest third D against A is +.001 [-.003, +.005].
- **What follows by the rules:** "A 1 MM COPY WOULD KNOW NO MORE". Too strong as a sentence: it would know a little more. The consequence stands: nothing is trained before Natalia has seen this.
- **What a 1 mm copy should give**, if its answers match what is asked as they did at 2 mm: agreement about .65, reading about .318, against .644 and .276 for the usual network at 1 mm. So the recipe's lead over the usual network would hold at 1 mm (+.04 at both sizes).
- The scan's protocol is told a little better from D than from A (T1 .52 against .47, FLAIR .37 against .35; chance .17).

**What this says beyond 1 mm.** A task can be judged in minutes, without a network. And it raises a question that the paper should answer: what does the network add, if a formula with weights learned from the pairs gives the same agreement and reading? Not yet compared: repeat scans, movement, another scanner (stage 486, part 2, had the network and not the formula), and other studies.

**My expectations:** NOT MORE (55%) right. Wrong: that 1 mm scans add nothing (75%), and that averaging less gains more than finer filters.

## Why there is a check before the training

Natalia said yes to one 1 mm training (up to 9 hours of a graphics card). While preparing it I found in stage 486's table that the new network's answers do exactly as well as the numbers it is asked for, worked out by formula without a network: agreement .641 against .645, reading .307 against .308. So what a 1 mm copy can know is set by what it is asked, and that can be measured without training.

## Log (GMT)

- **14:48** Natalia: "And do both".
- **14:52** The 2 mm scans are the 1 mm scans averaged over blocks of 2x2x2 voxels that begin at (-1, 0, -1): r .988 and .990 in two people (T1). Same 1,552 people in the same order in both banks.
- **14:55** Timed on the lab PC's card with made-up scans: twelve filters on the 1 mm scan add .48 s a step (about .67 s on a V100, where a usual 1 mm step takes 1.12 s): 10 hours, over the 9 approved. Four filters fit.
- **15:01** Unit tests 14 of 14 (`test493.py`).
- **15:03 to 15:04** Rehearsal on made-up scans (`trial493.sh`): every piece runs; the numbers made with scipy agree within 5e-6 of a spread. The second program differs by up to .004 there, only at a tenth of a trip: 72 made-up training people, and a tenth power of values that are nearly 0. On real people the two have agreed within .0003 (stages 486, 487).
- **15:05:23** Rules frozen. **15:05:36** part 1 started in the idle job; numbers made by 15:10:42, everything by 15:14:13.
- **15:14** Gates: stage 481's numbers score as before (0 away); set A against them .003 in agreement, .002 in reading; the card's version r above .999999; scipy's numbers within 1e-5 of a spread; second program within .0003 and the same words.

## Files

| | |
|---|---|
| `pairs493.py` | the numbers of a scan, for processor and graphics card |
| `check493.py`, `check493.sh` | part 1 |
| `recount493.py` | the second program |
| `start493.sh`, `inside493.sh` | starts part 1 in the idle job, brings back group results |
| `test493.py`, `trial493.sh` | unit tests, rehearsal |

# Part 2: the training (rules: RULES2.md, frozen 31 Dec 2026, 19:55:23 GMT)

Natalia, 31 Dec 2026, 19:15 GMT, after part 1's result: "Yes run all three plus the 1mm networks". One copy (seed 42), one cluster job, at most 9 hours of one graphics card.
**Copies 1 and 2:** Natalia, 31 Dec 2026, 20:25 GMT: "Yes", on the question "Do you want me to send the other two 1 mm copies as well, as two more cluster jobs of about 8 hours each on one graphics card?" No number of copy 42 was known then. So the three-copies clause of RULES2.md holds: both questions are asked once, of the three copies together.

## Part 2: the result (`back/net_42_1_2/answer.txt`, 272 new people, mean over copies 42, 1 and 2)

**IT HOLDS AT 1 MM, THE 2 MM NETWORK STAYS.** Read 1 Jan 2027, 05:41 GMT. All gates pass; the second program agrees in every word (largest distance .0004). No label and no scanner information in training, nothing applied after it.

| | agreement | reading | T1 alone | FLAIR alone | own parts | faintest third | count of what is shared |
|---|---|---|---|---|---|---|---|
| **new network, 1 mm** | **.641** | **.316** | .318 | .284 | .141 | .095 | 148 |
| usual contrastive, 1 mm (276) | .639 | .269 | .269 | .264 | .114 | .075 | 93 |
| new network, 2 mm (481, 487) | .641 | .306 | .306 | .273 | .136 | .091 | 125 |
| *usual contrastive, 2 mm (333)* | .605 | .266 | | | .112 | .075 | |
| the numbers asked for at 1 mm, no network | .651 | .318 | .322 | .287 | .143 | .097 | 158 |
| *new network's code before its answer layer, 1 mm* | .507 | .331 | .327 | .294 | .158 | .118 | 171 |

- **1a. Agreement against the usual 1 mm network: KEPT,** +.002 [-.011, +.016] (copies -.005, +.013, -.002).
- **1b. Reading, the same: READS MORE,** +.047 [+.034, +.062] (copies +.040, +.058, +.044; bar .015). Own parts +.027 [.019, .033], faintest third +.020 [.010, .030].
- **2. Against the 2 mm network, at the same agreement: NOT MORE,** +.011 [+.006, +.015] (copies +.008, +.012, +.012). Above 0 in every copy, below the bar of .015 set beforehand. Faintest third +.004 [-.001, +.009].

**What this says**
- The new network's gain does not hang on 2 mm scans: three copies at each of the two sizes read .04 to .05 more than the usual network, with no loss of agreement.
- **Where the gain lies differs.** At 2 mm the new network wins on both (agreement .641 against .605, reading .306 against .266). At 1 mm the usual network already agrees as well (.639), and the gain is in the reading only. The paper should not say that the recipe raises the agreement at 1 mm.
- Sharper scans give the usual network agreement and hardly any reading (.605 to .639, .266 to .269); they give the new network a little reading and no agreement (.306 to .316, .641 to .641).
- **The 2 mm network stays the paper's network:** 1 mm adds .011 for 7.1 hours of a graphics card against 1.3, and the other studies, rescans and graphs were all read with the 2 mm network.
- **Once more the network says what it is asked, no more.** Against the formula's numbers at the same agreement -.003 [-.006, -.000]; as they are .010 less agreement and the same reading. So at 1 mm too the formula does as well.
- Part 1's forecast for a 1 mm copy (agreement about .65, reading about .318) held for the reading; the agreement came out .01 lower.

**Not said by this stage:** whether the 16 parcels (stages 492, 499) add because they look region by region or because they see 1 mm scans. They were joined with the 2 mm network. These copies can tell, without training: the 1 mm network with the parcels against two copies of the 1 mm network. The sharper scans' own gain here (+.011 on ADNI) is no answer: it is one network against another, not a join. Natalia is asked.

**My expectations:** 1a KEPT (95%), 1b READS MORE (93%) and question 2 NOT MORE (80%) all right. Copy 42's agreement .650 expected, .639 found; its reading .318 expected, .316 found.

**Plain explanations that stay** (named before): the same 272 people have judged many stages, and the recipe was chosen on them at 2 mm; not tested at 1 mm: other studies, rescans, biomarkers.

## Before the freeze
- The whole job was rehearsed twice on made-up scans of 64 voxels on the lab PC's card, the second time with the very files that were frozen. Killed after step 650 and started again, it ends with the same weights as a run that never stopped (largest difference 0.0 over 50 tensors).
- Refused, as they must be: seed 1 without a yes, seed 7, a card that is too small, another file of numbers, a changed program, numbers of other people or of other scans, a seed that isn't the name's, stage 481's name, smaller moves. Gate M ends a run that can't finish in time, and a second start leaves it ended.
- Full size on noise scans, RTX 3090: 19.7 GB; the usual 1 mm network .92 s a step; this one 1.35 s with part 1's program and 1.21 s with the faster one, whose numbers differ by at most .0002 of their spread.

## Log (GMT)
- **19:55:41** files on the cluster, checked. **19:56:59** `burden-s493-net1mm-s42` sent, once, in an opening of the cluster's job service (looked at twice, 3 s apart). The service dropped out again: "Failed: There are issues with your connection to the cluster." No pod, no log. Stage 487's two jobs looked the same on 31 Dec and started by themselves within 56 and 79 minutes. Not sent again; `go493t.sh` waits for its log.
- **20:05** the rehearsal of the scoring stopped at once: the training prints its last error twice (on schedule and at its end) and the scoring wanted it once. Mended in `net493.py` (the same line twice counts as one). Then the whole scoring ran on made-up people and the second program agreed.
- **20:09:06** scoring programs frozen (`frozen3.sha256`), after rehearsals with one and with three copies.
- **20:26:03, 20:26:05** `burden-s493-net1mm-s1` and `-s2` sent, once each, on Natalia's yes of 20:25. Run:ai shows "Failed" for all three at 20:26:44, the job service is shut, no pod yet.
- **20:41:36** copy 42 started by itself, 45 minutes after it was sent (Tesla V100-SXM2, 32 GB). Copies 1 and 2 still wait.
- **20:44** copy 42: held-out loss before training 2.661, as stage 276's run; the faster way's numbers at most .0015 of their spread from part 1's (limit .01); 1.29 s a step at step 300, so about 7.5 hours with its looks.
- **20:49:43** copies 1 and 2 are no longer in Run:ai's list, and `describe` says "workload not found"; at 20:44:25 both were still listed ("Failed"). Not removed by this session or, as it says, by the fork. No log, no pod seen. On 21 Dec a job that was training was reported the same way (`HANDOFF_log.md`), so they are not taken for dead: `go493t.sh` keeps waiting for their logs. Sending them again would use the same names, which the cluster can't hold twice. Natalia is asked.
- **21:25** Natalia: "Sure", on the question whether to send copies 1 and 2 once more, as two jobs of about 8 hours, each on one graphics card, if they still haven't started by 22:00 GMT (`approved_again`). Added after the freeze: `again493t.sh`, which only sends. At 22:00 it looks at each copy's log and at Run:ai's list; a copy that has started or is listed again is not sent. It uses the same names, so the cluster can't hold two jobs of one copy, and the same command as the frozen `go493t.sh`, which keeps watching the logs. Dry run 21:28 passes (`dry_again.log`). No rule, program or measurement changes.
- **22:04** the send at 22:00 was refused ("workload with name 'burden-s493-net1mm-s1' already exists"), nothing was created, copy 2 was not tried. Run:ai's list of deleted jobs says why: both first jobs were deleted at 20:48:38, in the same instant, after failing at 20:26:21 with "failed calling webhook anyworkload-controller ... connection refused". So they can't start any more, but their names stay taken. Copy 42 had failed with another message ("issues with your connection to the cluster") and started later.
- **How to send while the service is unwell** (measured from stage 482's `service.log` and here): it answers for about 2 minutes and then refuses for about 5; the cluster picks new jobs up every 20 seconds and fails them for good if the service refuses at that moment. So send right after it has come back.
- **22:08** second version of `again493t.sh` (the first is kept as `again493t_first.sh`): names `burden-s493-net1mm-s1-b` and `-s2-b`, the same command as the frozen script but for the name (checked by program), sent once each right after the service comes back, only if nothing of the copy has started and its first job is deleted.
- **22:12** `burden-s493-net1mm-s1-b` sent 22:12:21 and `-s2-b` 22:12:24, once each, right after the job service came back (22:12:19). At 22:14 both are "Creating", without an error. The logs' START lines name the job's pod: at the scoring every START of a copy must come from its `-b` job.
- **22:17:34** copy 1 started (`burden-s493-net1mm-s1-b-kwpdc`, Tesla V100-SXM2, 32 GB), five minutes after it was sent. Copy 2 shows "There are issues with your connection to the cluster", the message after which copy 42 started by itself.
- **22:27:37** copy 2 started by itself (`burden-s493-net1mm-s2-b-rqspt`, Tesla V100-SXM2, 32 GB), 15 minutes after it was sent. All three copies are training.
- **1 Jan 2027, 03:47:54** copy 42 is trained: 25,594 s of a graphics card (limit 32,400), one start, its own checks pass (gate 1 and gate M), code saved. Its last error on the numbers asked for, in 64 people outside the training set: .0886 (T1) and .0741 (FLAIR). Not scored by itself: both questions are asked once, of the three copies. Copies 1 and 2 are at about step 15,400 and 14,900 of 20,000 (1.28 s a step).
- **05:23:46** copy 1 is trained (25,585 s of a graphics card), **05:33:45** copy 2 (25,583 s). Looked at before scoring, for all three copies: one start each, in the job sent for it (copies 1 and 2 in their `-b` jobs); the faster way's numbers at most .0015 of their spread from part 1's (limit .01); gate 1 and gate M pass; no value that is not finite. Last error on the numbers asked for, 64 people outside the training set: .0886 and .0741 (copy 42), .0889 and .0733 (copy 1), .0878 and .0740 (copy 2), T1 and FLAIR. No job of this stage holds a graphics card any more.
- **05:35** scoring of the three copies together started in `burden-s355-recount2` (`inside493b.sh 42 1 2`), processors only. No copy was scored by itself before.
- **05:40:36** scoring done (six minutes): gate 2 (the saved codes give the training's own error within .0002), gate 3 (everything scored before comes back exactly), the second program agrees in every word, no subject ID in what came back, frozen files unchanged. **05:41** read.
- **05:42** the made-up rehearsal data (`/data/natalia/stage493_trial/world`, 1.1 GB, made by this stage) is deleted; the rehearsals' logs beside it are kept. `trial493t.sh` makes it again.
