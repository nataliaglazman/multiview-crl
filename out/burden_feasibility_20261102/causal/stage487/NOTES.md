# Stage 487: does the new network hold in three copies?

Rules: `RULES.md` (see `frozen_at.txt`; programs in `frozen.sha256`). By Claude session c307db05 (project chat).
**Status: READ, 31 Dec 2026, 13:57 GMT. All gates pass, the second program agrees.**

## Result: IT HOLDS, USE IT IN PLACE OF THE HAND-MADE TASK

272 new people, three copies of each network (seeds 42, 1, 2). Intervals: people and copies drawn again.

| | agreement (copies) | number by number | reading, both scans (copies) | T1, FLAIR alone | own parts | faintest third | protocol told from T1, FLAIR |
|---|---|---|---|---|---|---|---|
| usual contrastive | .605 (.599, .611, .606) | .823 | .266 (.268, .265, .265) | .269, .253 | .112 | .075 | .43, .38 |
| LD, hand-made fine detail, as it is | .346 (.344, .345, .348) | .654 | .320 (.323, .319, .319) | .314, .272 | .147 | .101 | .48, .39 |
| new network, its code | .514 (.512, .511, .519) | .800 | .319 (.321, .317, .318) | .315, .283 | .151 | .110 | .48, .38 |
| **new network, its answers** | **.641 (.641, .639, .643)** | **.859** | **.306 (.307, .306, .304)** | .306, .273 | .136 | .091 | .47, .33 |

| question | word | numbers |
|---|---|---|
| 1a. agreement, answers minus usual | **KEPT** | +.036 [.025, .047]; copies +.042, +.028, +.037 |
| 1b. reading, answers minus usual | **READS MORE** | +.040 [.026, .052]; copies +.039, +.041, +.040 |
| both new copies by themselves | **yes** | |
| 2. reading, answers minus LD after the step, at the answers' agreement | **NO WORSE** | +.003 [-.011, .015]; copies +.003, +.002, +.003 |
| 3. reading, answers minus the network's own code after the step | **NO WORSE** | -.002 [-.008, .004] |

Described:
- **Against the usual network** also more of the own parts (+.024 [.015, .032]) and of the faintest third (+.016 [.005, .026]; with seed 42 alone it was not clear, stage 486).
- **LD as it is** reads .015 [.007, .024] more, but its two scan types agree .295 less.
- **At the same agreement as LD** nothing differs: own parts +.002 [-.004, .007], faintest third +.001 [-.008, .008].
- **Cost of the answers against the network's own code:** reading -.013, own parts -.015, faintest third -.020; after the step at the same agreement the code still holds a little more of the faintest third (.011 [.007, .016]).
- The answers tell the scanner's protocol about as well as the usual code does (.47 and .33 against .43 and .38), so the extra agreement is not a better record of the scanner.
- The three copies lie within .004 of each other in agreement and .003 in reading.

**What it means for the paper.** The new network meets both conditions in every copy: T1 and FLAIR agree at least as much as in the usual network, and more anatomy is read. It does as well as the draft's method, without hand-made targets and without an alignment step after training. It is not better than the draft's method in what is read; the gain is that nothing has to be chosen by hand or applied afterwards.

**Not shown.** The same 272 people chose the recipe and have judged many stages; the copies test luck in training, not in people. One draw of the random filters. Not tested: other studies, 1 mm, rescans of the new copies, the implanted factor. For graphs answers or code is open (stage 488), and one copy only.

## Gates (all pass)
1. Each run differs from the usual network's run of its seed only in the task (the job's own check). 2. Answers against the asked numbers: .0002 from what training printed, both copies. 3. Usual and LD, copies 1 and 2: within .00005 of stage 478; seed 42 exactly as in stage 486. 4. Second program: every word the same, one value at most .00025 apart, intervals .00026.

## Approval
Natalia, 31 Dec 2026: "sure", on the question quoted in `RULES.md`. Covered: two trainings (seeds 1 and 2, at most 110 minutes of a graphics card each) and their scoring, inside the same two jobs.

## Files
| file | what it does |
|---|---|
| `train487.sh` | stage 481's training script with another seed and its own folder; nothing else differs (`diff ../stage481/job_train481.sh train487.sh`) |
| `score487.py`, `recount487.py` | scoring of one copy, then of all three; the second program |
| `job487.sh` | one job: training, scoring of that copy, and, if the other copy is scored already, all three together |
| `send487.sh`, `go487.sh` | copies the files and sends both jobs once; waits for them and brings back group results only |
| `test487.py`, `trial487.sh` | the tests below |

## Tests before freezing (11:12 to 11:18 GMT)
- 16 of 16 unit tests: both programs give the same mean, interval, level and words in 30,000 made-up outcomes; every word can be said; gate 3's numbers are stage 478's.
- Both jobs side by side on made-up scans (200 steps): training, gates, scoring, second program; the job that ends second puts the copies together. Seed 42 is refused. The scoring stops when an old network scores differently and for another copy's log.

## Log (GMT)
- **11:18:06** frozen. **11:18:59** files on the cluster, checked.
- **The cluster's job service** (`anyworkload-controller.runai.svc`) is up for about 2 minutes and down for about 5, again and again since 09:37 (`service.log` of stage 482). Both jobs were sent in the first seconds of an opening (11:19:42 and 11:19:44) and accepted. Until 11:22:43 "The workload is being created in the control plane", then "Failed: There are issues with your connection to the cluster. Contact your administrator." No pod, no log. Not sent again. `go487.sh` waits in case they start.
- **11:26** a first look at whether the lab PC could train instead, on made-up scans of full size: not usable, because stage 488 used the processors. To be repeated.
- **11:42** timed on the lab PC with the processors free (RTX 3090, made-up scans of full size in memory, since deleted): .15 s a step, 9.3 GB of the card, 95% busy, so about 50 minutes for 20,000 steps, plus the evaluations. Doing it here would need the people's scans on this PC: only with Natalia's OK. Not started.
- **11:41** the job service still comes and goes (refused at 11:40:27, open from about 11:40:55). Natalia asked what to tell the administrators; a message was drafted for them to send.
- **12:15:47** `burden-s487-net-s1` started by itself (dgx1-c, V100): the job service stayed up longer than usual, from about 12:11 to 12:15:20, and in that time Run:ai started two jobs that it had accepted during the fault. It refused again from 12:15:51, so the fault is not over. Not sent again. `burden-s487-net-s2` still shows "Failed"; it may start the same way, so it is not sent again without first removing it. The lab PC is not needed for the training; no scan was copied.
- **12:38:35** `burden-s487-net-s2` started by itself as well (V100). Neither job was sent a second time.
- **13:27:44** seed 1 trained (4,317 s of a V100), scored by 13:33:23. **13:50:42** seed 2 trained (4,327 s), scored 13:56:27; `ANSWER DONE` 13:56:32, `RECOUNT AGREES` 13:56:33. Expected by me: .62 to .66 and .300 to .312, all words as they came.
