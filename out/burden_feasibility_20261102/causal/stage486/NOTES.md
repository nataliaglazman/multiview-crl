# Stage 486: the new network's own answers as its code, and how steady it is between scans

Rules: `RULES.md` (see `frozen_at.txt`; programs in `frozen.sha256`). By Claude session c307db05 (project chat). No training.
**Status: READ, 31 Dec 2026, 11:06 GMT. USE THE ANSWERS. All gates pass; the second program agrees in every word.**

## Part 1 (seed 42, 272 new people; `back/answer.txt`, `back/recount.txt`)
The new network (stage 481) ends in one straight layer that turns either scan's 512-number code into 292 **answers**: the patterns T1 and FLAIR share, the weakly shared ones quieter. Here the answers are the code.

| | agreement | number by number | 64 directions | reading | own parts | faintest third |
|---|---|---|---|---|---|---|
| usual contrastive (333) | .599 | .81 | .504 | .268 | .117 | .082 |
| agnostic (476) | .231 | .62 | .434 | .322 | .158 | .123 |
| new network (481), its code | .512 | .80 | .605 | .321 | .152 | .112 |
| **new network, its answers** | **.641** | **.86** | **.609** | **.307** | **.136** | **.091** |
| the numbers it was asked for, no network | .645 | .86 | .617 | .308 | .139 | .094 |
| *at the answers' agreement (.641):* its code after stage 474's step | .641 | | | .309 | .142 | .101 |
| *at the answers' agreement:* LD (418) after the step | .641 | | | .304 | .134 | .090 |

- **1. RAISES IT:** the answers agree better than the code, +.129 [+.123, +.134].
- **2a. Agreement KEPT:** above the usual network's, +.042 [+.033, +.051]. **2b. READS MORE:** +.039 [+.025, +.052].
- **3. NO WORSE** than the step after training at the same agreement, -.002 [-.007, +.003].
- **What follows: USE THE ANSWERS.** One training gives a code that meets both conditions of the paper with nothing applied afterwards. Worth two more copies (not started; asked).

**Described, not judged by a rule:**
- **What it costs.** The answers read .014 less than the code, mostly fine detail. At the same agreement the step keeps a little more of it than the answers do: own parts -.006 [-.009, -.004], faintest third -.010 [-.015, -.006]. In the faintest third the answers are not shown to read more than the usual network (+.009 [-.001, +.019]).
- **The answers' own sizes matter.** They were mixed by the study's fixed turn, so that loud patterns stay loud, as the asked numbers were in stage 481. With every answer made equally loud they agree .170 and read .280. Measures that don't depend on size: 64 directions .609 (code .605, usual .504); shared count 124.7 (code 147.0, usual 83.7).
- **Not a matter of a smaller code:** any 292 random mixtures of the code agree .518 and read .302.
- **Where the gain comes from** (`after486.py`, `back/after.json`; added AFTER the results above were read). The 292 directions that the answer layer uses, at the code's own sizes, agree .533 and read .316. So leaving out what the answers ignore gives +.021 [+.019, +.023] of the +.129; turning the weakly shared patterns down gives +.108 [+.104, +.113]. The ignored part (220 directions, 13% of the code's variance) agrees .394 and still reads .238.
  **This corrects what I told Natalia before the test**, that the loss is in what the code holds beyond its answers. That is a sixth of it. Punishing that part in training would gain about .02 and is not worth a run.
- Scanner's protocol told (chance .17), T1 and FLAIR: answers .47, .31; code .48, .38; usual .42, .41. No sign that the agreement gained is the scanner's.
- A reader learned on one scan type reads the other: answers .270 and .297, code .278 and .305, usual .236 and .261.

## Part 2 (lab PC; stage 484's tests; `rescan.txt`, `rescan.json`)
How far a code moves between two scans of one person, over the distance between two people:

| | usual (333) | agnostic (476) | new network (481) | its answers |
|---|---|---|---|---|
| another visit, same scanner (9 volunteers) | .040 | .074 | .049 | .040 |
| another scanner (20) | .155 | .180 | .133 | .096 |
| strong movement (147) | .235 | .248 | .181 | .135 |
| slight movement (141) | .134 | .155 | .114 | .084 |
| extra from another scanner, the same nine | .103 | .094 | .076 | .048 |
| small change of contrast, T1 / FLAIR | .008 / .003 | .016 / .008 | .013 / .006 | .010 / .005 |
| that change told from the code (R2), T1 / FLAIR | .50 / .06 | .73 / .51 | .67 / .37 | .59 / .26 |
| directions it spreads over, T1 / FLAIR | 62 / 61 | 161 / 161 | 96 / 97 | 65 / 66 |

- **4a. New network against the agnostic one: LOWER in all four** (same scanner -.025 [-.041, -.015]; another scanner -.047 [-.053, -.041]).
- **4b. Against the usual one: LOWER for another scanner** (-.021 [-.037, -.006]) **and for movement** (-.055 [-.068, -.043]; slight -.020 [-.028, -.013]); **UNRESOLVED on the same scanner** (+.009 [-.005, +.031]).
- **4c. Answers against the new network's code: LOWER in all four.** Described, answers against the usual network: another scanner -.059 [-.077, -.040], strong movement -.100 [-.117, -.085], same scanner -.000 [-.016, +.024].
- So stage 484's "less repeatable" holds for the older agnostic network, not for the new one. Steadier does not mean emptier here: the answers read more than the usual network. A change of contrast is still told more easily than from the usual network, above all from FLAIR, but it moves the answers by 1% or less of the distance between two people.
- I had expected the new network to be less steady than the usual one. Wrong for scanner and movement.

**Limits:** one copy of each network; nine volunteers with repeat visits; the answers are scaled over 710 training people in part 2 and 1,121 in part 1; other studies, 1 mm and the implanted factor are not tested.

## Approval
Natalia, 31 Dec 2026: "yes", on the question quoted in `RULES.md`. Covered: these two tests, and copying the new network's weights to this PC (`/data/natalia/stage486/aligned_42.pt`, the same checksum as on the cluster; the file holds weights and running averages, nothing of any person). More copies are not covered.

## Files
| file | what it does |
|---|---|
| `score486.py`, `recount486.py` | part 1 and the second program |
| `job486.sh`, `start486.sh`, `inside486.sh` | part 1 inside `burden-s355-recount2` (idle in two looks beforehand); one thread a process |
| `rescan486.py` | part 2, with stage 484's functions (`analysis484.py`, `repeat484.py`, only read) |
| `after486.py` | where the gain comes from; written after part 1 was read |
| `test486.py`, `test_rescan486.py`, `trial486.sh` | the tests below |
| `back/` | group results from the cluster. Files with one row a person stay in `adni/stage486/local` there |

```bash
source ../stage481/env481.sh; export PYTHONPATH=$C/stage486:$PYTHONPATH; $PY test486.py; $PY test_rescan486.py   # tests
bash inside486.sh            # part 1 (needs the job)
$PY rescan486.py run         # part 2 (graphics card, about 50 s)
```

## Tests before freezing (10:55 to 11:01 GMT; no number of this stage existed)
- 18 of 18 and 4 of 4 unit tests: the answers and the error are the training's own; what lies in the remainder changes no answer; both programs give 20,000 made-up outcomes the same word.
- The whole job on stage 481's made-up scans runs to the end and recounts. It stops for an answer layer 10% louder, for T1 and FLAIR swapped, for people in another order and for codes of other people.
- **Found while writing:** the network gives its answers strongest first, not in the turned order in which stage 481 scored the asked numbers. So the answers get the same turn (in the rules before freezing).

## Gates
1. Error of the answers from the saved codes against what the training printed: .1036/.1037, .1027/.1029, .1267/.1268, .1101/.1103 (largest distance .0002).
2. Stage 481's table comes back exactly.
3. Second program: values within .00013, differences and intervals within .00015, every word the same.
4. Stage 484's numbers come back within 1e-14; the new network's mean correlation is .8005 here and on the cluster; the shifts worked out a second way are the same.

## Log (GMT)
- **10:52** claimed. **11:01:34** frozen. **11:01:37 to 11:03:32** part 1. **11:04 to 11:05** part 2, after stage 482's session said that the PC is free. **11:05:25** `after486.py` in the same job. Nothing of this stage is left running.
