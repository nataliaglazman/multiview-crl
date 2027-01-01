# Stage 486: is what the new network says a better aligned code than the code itself? And is the new network steadier between scans?

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`. No training.

**Asked for by Natalia, 31 Dec 2026.** "i wonder if there is a way to further improve the new network in terms of alignment?", then "yes" to: "Do you want me to run these two small tests on the new network, with no training: (1) use its answers as its code, inside your idle cluster job `burden-s355-recount2`, and (2) copy its weights (no patient data) to this PC and repeat Codex's repeat-scan and contrast tests once stage 482 has finished here?"

**New network** = stage 481's (seed 42, step 20,000). Its code has 512 numbers a scan. In training one straight layer turned either scan's code into 292 numbers, its **answers**: the patterns that T1 and FLAIR share, the weakly shared ones asked for more quietly. The training asks that the code holds these patterns. It never asks that the code holds nothing else.

## Known before writing (seed 42, 272 new people; measures as in stage 481)

| | agreement | reading | own parts | faintest third | 64 strongest directions agree |
|---|---|---|---|---|---|
| usual contrastive (333) | .599 | .268 | .117 | .082 | .504 |
| new network (481), its code | .512 | .321 | .152 | .112 | .605 |
| the numbers it was asked for, no network | .645 | .308 | .139 | .094 | .617 |
| new network, a third of stage 474's step afterwards | .599 | .314 | | | |

So the code's strongest directions agree as well as what was asked for, and its weaker remainder does not. The answers miss the asked numbers by .104 and .103 of their spread in training people, .127 and .110 in others (T1, FLAIR). Stage 484: the older agnostic network (476) is less repeatable than the usual one, and a small change of contrast is told from it more easily.

## Part 1: the answers as the code (cluster, processor only)

**The answers:** the finished code, scaled as in training (here over the 1,121 training people), through the network's own answer layer. They come strongest first and at their natural size. The scoring makes all numbers of a code equally loud, so they are first mixed by the study's fixed random turn, exactly as the asked numbers were in stage 481. The turn uses no label and loses nothing. Nothing is fitted.

Scored like every code of stage 481: same 272 people, folds, 1,000 draws, reader, trips of stage 474's step.

**1. Do the answers agree better than the code?** Answers minus code: **RAISES IT** if at least +.03 with the interval above 0; **LOWERS IT** the other way round; **ABOUT THE SAME** if the whole interval lies within .03 of 0; else **CAN'T TELL**.

**2. Do the answers meet both conditions of the paper?** Stage 481's words, against the usual network as it is. (a) Agreement: **KEPT** if the interval lies above -.03; **LOWER** if at most -.03 with the interval below 0; else **CAN'T TELL**. (b) Reading: **READS MORE** if at least .015 more with the interval above 0; **NOT MORE** if under .015 with the interval's top under .03; else **CAN'T TELL**.

**3. Are they as good as the step after training?** The answers' reading minus the same network's code after as much of the step as brings it to the answers' agreement. **BETTER:** at least .015 more, interval above 0. **WORSE:** more than .005 less, interval below 0. **NO WORSE:** at most .005 less and the interval's lower end above -.015. Else **CAN'T TELL**. **NOT ALIGNED** if the answers agree no better than the code. **OUT OF REACH** if the code does not get there with four trips.

**What follows** (anything new is asked for, never started):
- **USE THE ANSWERS:** 1 RAISES IT, 2a KEPT, 2b READS MORE, 3 BETTER or NO WORSE. The answers are the new network's code and nothing is applied after training. Worth two more copies.
- **HELPS, NOT ENOUGH:** 1 RAISES IT and 3 BETTER or NO WORSE, but 2a or 2b does not hold.
- **KEEP THE STEP AFTER TRAINING:** 1 says ABOUT THE SAME or LOWERS IT, or 3 says WORSE or NOT ALIGNED.
- **NO CHOICE FROM ONE COPY:** anything else.

**Described, with no word of their own:**
- *the remainder*: the 220 directions of the code that the answer layer ignores, how they agree and what they read, and their share of the code's variance. If they agree badly, that is where the agreement is lost. What they read is what would be given up.
- *any 292*: 292 random mixtures of the code. If they agree as well as the answers, the gain comes from a smaller code and not from the answers.
- *every answer equally loud*: the answers without the turn.
- own parts and the faintest third, also at the same agreement; LD, the draft's fine-detail network, after the step at the answers' agreement; T1 alone, FLAIR alone; number by number; the reader used on the other scan type; the count of what is shared; the scanner's protocol.

## Part 2: stage 484's tests on the new network (lab PC, after stage 482 has finished there)

Stage 484's own functions, scans and draws, for four codes: usual, agnostic (476), the new network's code, its answers (scaled here over the 710 training people whose scans are on this PC). Distances between two scans of one volunteer, over the distance between two people.

**4.** The words of stage 484: **HIGHER** if the interval of the paired difference lies above 0 and both other ways of scaling agree in sign; **LOWER** the other way round; else **UNRESOLVED**. For another visit on the same scanner (9 volunteers), another scanner (20), strong movement (147), slight movement (141): (a) new network minus agnostic, (b) new network minus usual, (c) answers minus the new network's code.

**5.** Described: how well a small change of contrast is told from the code (R2) and how far it moves the code; the extra shift that comes with another scanner in the nine volunteers who also had repeat visits; how many directions the code spreads over; how well the scanner and movement are told.

## Gates (if one fails, nothing is read until it is explained)

1. The answers made from the saved codes miss the asked numbers by what the training itself printed at step 20,000, within .005, in both groups and both scans. The two answer layers are one.
2. Stage 481's pieces are used as they are and give stage 481's table.
3. A second program, which makes the answers by itself, agrees within .002 and in every word.
4. Part 2: usual and agnostic come back as stage 484 saved them, within .0001. The new network's codes made here have the cluster's mean correlation number by number, within .002. The shifts between visits and scanners, worked out a second way (stage 484's second program), are the same.

## Plain explanations, named before the results

1. **The answers can't tell more than the code**, because they are made from it by a straight line. A gain in agreement is bought by leaving things out. The question is only whether that is a good price, and whether the network can do by itself what the step does afterwards.
2. The step chooses its penalties on new people's pairs (without labels); the answers don't. That favours the step.
3. What both scans share can be the scanner. The protocol reading shows it.
4. Better repeatability can come from holding less. It is quoted beside the reading.
5. One copy of each network, nine volunteers with repeat visits, and 272 people who have judged many stages.

**Expected (mine):** agreement of the answers .57 to .65, reading .30 to .315. 1: RAISES IT (75%). 2a: KEPT (60%). 2b: READS MORE (90%). 3: NO WORSE (70%). USE THE ANSWERS: 50%. The remainder agrees below .35 and still reads more than .20. Part 2: the new network is steadier than the agnostic one on the same scanner (70%), and not as steady as the usual one.

**Not tested here:** more copies, other studies, 1 mm, the factor implanted in ADNI's scans, and any new training.
