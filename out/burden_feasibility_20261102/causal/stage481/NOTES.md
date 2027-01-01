# Stage 481: alignment built into the agnostic network's training, against the same step applied afterwards

Rules: `RULES.md` (see `frozen_at.txt`; programs in `frozen.sha256`). By Claude session c307db05 (project chat).
**Status: READ, 31 Dec 2026, 10:40 GMT. NOT ENOUGH BY ITSELF, but nearly free. All gates pass; the second program agrees in every word.**
**Later the same day (stage 486): the network's own answers, used as its code, agree .641 and read .307 with nothing applied after training.** They meet both conditions.

## Results (seed 42, one training; 272 new people; `back/step.txt`, `back/net.txt`; picture `figure/alignment-built-in.png`)
| | agreement | number by number | reading | own parts | faintest third |
|---|---|---|---|---|---|
| usual contrastive (333) | .599 | .81 | .268 | .117 | .082 |
| agnostic (476) | .231 | .62 | .322 | .158 | .123 |
| **alignment built in (481)** | **.512** | **.80** | **.321** | **.152** | **.112** |
| the numbers it was asked for, no network | .645 | .86 | .308 | .139 | .094 |
| *at the usual network's agreement (.599):* | | | | | |
| 481 + 0.31 trips | .599 | | .314 | .146 | .106 |
| LD (418) + 0.79 trips | .599 | | .309 | .137 | .092 |
| 476 + 2.4 trips | .599 | | .304 | .138 | .101 |

- **3, main (built in against the step afterwards, at agreement .512): NO WORSE,** +.009 [-.002, +.019].
- **2a: agreement LOWER** than the usual network's, -.087 [-.095, -.078]. **2b: READS MORE,** +.053 [+.040, +.066].
- **1a: READS MORE** (476 after the step against the usual network, +.036 [+.026, +.047]). **1b: CAN'T TELL** against LD with the same step, -.005 [-.012, +.002].
- **What follows: NOT ENOUGH BY ITSELF.** The training more than doubles the agreement and costs .001 in reading, but the codes do not agree as well as the usual network's.

**Described, not judged by a rule:**
- With about a third of a trip added, 481 agrees as well as the usual network and reads .314. At that agreement it reads more than 476 with the step (+.010 [+.001, +.019]; own parts +.008 [+.005, +.012]) and as much as LD with the step (+.005 [-.005, +.013]), more in own parts (+.009 [+.004, +.014]) and in the faintest third (+.013 [+.007, +.019]). One training each: this has to hold in more copies before it is claimed.
- Number by number (the paper's z1 = z2) 481 is where the usual network is (.80, .81); in the 64 strongest directions above it (.605, .504).
- Now the network, not the task, sets the limit: its numbers agree .645, its code .512. (476: .230 and .231.) Turning the patterns down further would therefore close only part of the gap.
- Scanner's protocol told from the code (six kinds, chance .17): T1 .48, FLAIR .38; 476 .52, .41; usual .42, .41. No sign that the agreement gained is the scanner's.

**Limits:** one copy; both changes were made at once; the step's penalties are chosen on new people's pairs, 481's training never sees them.

## Approval
Natalia, 31 Dec 2026, 08:18 GMT: "sure let's try it", on the question "Do you want me to write the rules for this as a new stage, then send three jobs to the cluster: the alignment step on the agnostic network we already have, one training run with both changes (about 1.2 GPU hours), and the scoring of both?". Covered: `burden-s481-step`, `burden-s481-net`, `burden-s481-read`. More copies are not covered.

## Files
| file | what it does |
|---|---|
| `pull481.py` | how far down the weakly shared patterns go (t trips, no label), and the numbers that the new network must say |
| `run481.py` | the training: calls stage 476's own (`run476.py`), with one answer layer for both codes |
| `score481.py` | agreement and readings of every network, as it is and after stage 474's trips; the words of the rules |
| `recount481.py`, `recount478.py` | the second program: own code for the step, the agreement, the reader and the words (`recount478.py` is stage 478's, byte for byte) |
| `job_score481.sh`, `job_train481.sh`, `go481.sh` | cluster jobs, and the script that sends one job once and brings back group results. The training refuses to start unless `pull.txt` says TRAIN |
| `test481.py`, `trial481.sh` | the tests below |
| `back/` | group results from the cluster |

Files with one row a person stay in `adni/stage481/local` on the cluster.

## Tests before freezing (31 Dec, 08:25 to 08:45 GMT; no number of this stage existed)
- **27 of 27 unit tests** (`test481.py`): the turn of stage 476's numbers is taken back exactly; strengths become r^(1 + 2t); the smallest t that is enough is taken; the answer layer is one, learns from both scans, and leaves every later random draw as in stage 476's run; both programs give 20,000 made-up outcomes the same word.
- **Real saved codes** of five networks on this PC (seed 42, 982 people, stand-ins in the place of the old and new network): stage 474's saved agreements and readings come back to the fourth decimal (nine points; largest distance .00005). The second program agrees within 1e-9 and in every word, for question 1, for "not aligned", and for question 3's own comparison.
- **Gate 2 by itself:** stops for a wrong network, for one trip .006 away and for a count 1.2 away; passes for the saved ones.
- **The job scripts on made-up scans** (`trial481.sh`, 200 steps): the training refuses to start before the strengths are there and after STOP; the net job refuses before the training is done; training, export and scoring run to the end.
- Two faults found there and mended before freezing: scoring stopped when no numbers were asked for (after STOP), and question 1 had no word for a network that never gets to the usual one's agreement (now OUT OF REACH, in the rules and in both programs).
- The gates on saved values are off in rehearsals (`S476_TRIAL`), and `S481_WANTED` sets the wanted agreement there. No cluster job sets either.
- `diagram/`: the picture of the proposal. Its bars show r^3 only as an illustration; t is set by the rule.

## Log (GMT)
- **31 Dec, 08:45:** `burden-s481-step` sent (question 1; also makes the numbers for the training).
- **08:46: TRAIN at t = 1.25** (`back/pull.txt`). In the 159 people neither trained nor scored, the numbers asked for agree .546; the usual network's codes .506; stage 476's numbers .158. One trip was not enough (.482). 292 numbers a scan type are kept (stage 476: 512). Gate 1 passes: strengths the same in both scans, never rising, mean square 1; the card's version r above .999.
- **08:46:** `burden-s481-net` sent and started on a V100; its log shows one answer layer, 512 to 292, each code its own scan's numbers; .21 s a step, so about 70 minutes.
- **08:50: question 1 read** (`back/step.txt`; gate 2 passes, largest distance .0005; the second program agrees). Seed 42, 272 new people, at the usual network's agreement (.599):
  - **1a. READS MORE:** the agnostic network after the step reads .304, the usual one .268: +.036 [+.026, +.047]. Own parts +.021 [+.015, +.027], faintest third +.019 [+.009, +.027].
  - **1b. CAN'T TELL** against LD with the same step: .304 against .309, -.0053 [-.0120, +.0024]; the limit for NO WORSE was -.005. Described: own parts +.001 [-.003, +.005]; faintest third +.008 [+.003, +.014] for the agnostic network.
  - The agnostic network needs between two and four trips to get there (two: .576; four: .695); LD needs less than one. The step costs it .018 in reading (.322 as it is).
  - The numbers that the new network is asked for, without a network: agreement .645, reading .308, number by number .86.
- **08:51:** the cluster list calls `burden-s481-net` and `burden-s481-step` "Failed"; the pod runs (step 1,150 at 08:50:49, .20 s a step) and the step job ended with JOB DONE. Run:ai's own message: "There are issues with your connection to the cluster." The label is not used here; the job logs are.
- **09:58: training done** (`back/B42.json`, 4,333 s of graphics card; the job's own check of gate 3 passes). Last 50 steps: error of the asked numbers .119 T1, .114 FLAIR; on unmoved scans at step 20,000: .104 and .103 in 128 training people, .127 and .110 in 128 others (1 = guessing the mean). Match among 32 people: 1.000, as its partner's.
- **09:58:** the scoring (`burden-s481-read`) is not sent yet: the cluster's job service refuses connections on and off since about 09:37 GMT (webhook `anyworkload-controller.runai.svc`), and jobs sent in that time never got a pod (`burden-s483-agree`, `-r1`, `-r2`, `burden-s482-graph`).
- **10:35: the scoring ran inside `burden-s355-recount2`** (`inside481.sh`, `start_inside.sh`; Natalia: "sure", on "Do you want me to run the stage 481 scoring now inside your leftover cluster job `burden-s355-recount2`, instead of waiting for the cluster to take new jobs?"). The job was idle in two looks. The frozen `job_score481.sh net` as it is, with one thread a process (stage 355's note: several threads hung there). No job `burden-s481-read` was sent. Done 10:40:10; nothing of this stage is left running there.
- **10:40: read.** Largest distance between the two programs 6e-9 in a value, 5e-14 in a difference.
