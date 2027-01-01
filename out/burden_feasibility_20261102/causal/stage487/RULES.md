# Stage 487: does the new network hold in three copies?

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`.

**Asked for by Natalia, 31 Dec 2026.** "sure", on the question "Do you want me to train two more copies of the new network (seeds 1 and 2, two new cluster jobs, about 1.2 GPU hours each), then score their answers against the three copies of the usual and hand-made networks?"

**Approved:** two trainings (seeds 1 and 2; at most 110 minutes of a graphics card each) and the scoring, which runs at the end of the same two jobs. Nothing else.

**The new network** = stage 481's: random filters, the patterns that T1 and FLAIR share as a second task beside the match, one answer layer for both codes, weakly shared patterns asked for more quietly. **Its code here is its answers** (stage 486): the finished 512 numbers, scaled over the 1,121 training people, through the network's own answer layer, 292 numbers, mixed by the study's fixed turn so that loud patterns stay loud. Nothing is applied after training.

**The two new copies** are trained by stage 481's programs as they are, with another seed: other starting weights, other batches, other small moves of the scans. The numbers asked for are the same in every copy, so the copies do not show what another draw of the random filters would do.

## Known before writing (272 new people)

| | agreement: seeds 42, 1, 2 | reading: seeds 42, 1, 2 |
|---|---|---|
| usual contrastive (333) | .599, .611, .606 | .268, .265, .265 |
| LD, the draft's hand-made fine detail (418) | .344, .345, .348 | .323, .320, .319 |
| **new network, its answers** | **.641**, ?, ? | **.307**, ?, ? |
| new network, its code | .512, ?, ? | .321, ?, ? |

Seed 42, at the answers' agreement: LD after stage 474's step reads .304, the new network's own code after the step .309.

## Scoring

Stages 481's and 486's programs: same 272 people, folds, 1,000 draws, reader and trips of the step. Every comparison is made inside a seed (copy 1 of one network with copy 1 of the other) and averaged over the three. Intervals: people and copies are both drawn again, as in stages 406 and 474.

## Questions

**1. Main: do the answers meet both conditions of the paper, against the usual network?**
- (a) Agreement: **KEPT** if the interval lies above -.03; **LOWER** if at most -.03 with the interval below 0 and below in all three copies; else **CAN'T TELL**.
- (b) Reading: **READS MORE** if at least .015 more, interval above 0, more in all three copies; **NOT MORE** if under .015 with the interval's top under .03; else **CAN'T TELL**.
- **The two new copies by themselves:** each has to agree no more than .03 below its usual partner and to read at least .015 more. Seed 42 chose the recipe, so only these two can contradict it.

**2. Against the hand-made task.** The answers' reading minus LD's after as much of the step as brings that copy of LD to the answers' agreement. **BETTER:** at least .015 more, interval above 0, more in all copies. **WORSE:** more than .005 less, interval below 0, less in all copies. **NO WORSE:** at most .005 less and the interval's lower end above -.015. Else **CAN'T TELL**. **OUT OF REACH** if a copy of LD does not get there with four trips.

**3. Against the step after training on the same network's code**, at the answers' agreement: the words of question 2.

**What follows:**
- **IT HOLDS, USE IT IN PLACE OF THE HAND-MADE TASK:** 1a KEPT, 1b READS MORE, both new copies by themselves, and 2 BETTER or NO WORSE.
- **IT HOLDS, THE HAND-MADE TASK IS NOT REPLACED:** the same for question 1, but 2 says anything else.
- **IT DOES NOT HOLD:** 1a LOWER or 1b NOT MORE.
- **CAN'T TELL YET:** anything else.

**Described:** own parts and the faintest third, against the usual network and at the same agreement; LD as it is, without the step; T1 alone, FLAIR alone; number by number; 64 directions; the reader used on the other scan type; the count of what is shared; the scanner's protocol; how far apart the copies are.

## Gates (if one fails, nothing is read until it is explained)

1. Each new run differs from the usual network's run of its seed only in the task (the job's own check, as in stage 481).
2. The answers made from the saved codes miss the asked numbers by what that training printed at its last step, within .005. The two answer layers are one.
3. What was scored before comes back: usual and LD, copies 1 and 2, as they are within .002 of the table above; seed 42 as in stage 486.
4. A second program, which makes the answers by itself, agrees within .002 and in every word.

## Plain explanations, named before the results

1. The 272 people have judged many stages, and the recipe was chosen on them. Copies test luck in training, not luck in people.
2. The answers are made from the code by a straight line: a gain in agreement is bought by leaving things out, mostly in the faintest measures.
3. The step after training chooses its penalties on new people's pairs (without labels); the answers don't. That favours LD and the code in questions 2 and 3.
4. LD's targets were made by hand and the new network's were chosen by the pairs. If they read alike, the gain is in needing no hand-made choice, not in more anatomy.
5. What both scans share can be the scanner. The protocol reading shows it.

**Expected (mine):** the new copies agree .62 to .66 and read .300 to .312. 1a KEPT (90%), 1b READS MORE (90%), both new copies by themselves (85%). 2: NO WORSE (65%), CAN'T TELL (25%). 3: NO WORSE (80%).

**Not tested here:** rescans of the new copies (their weights would have to be copied to the lab PC), another draw of the random filters, other studies, 1 mm, the factor implanted in ADNI's scans, and biomarkers.
