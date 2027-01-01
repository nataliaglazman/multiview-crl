# Stage 481: alignment built into the agnostic network's training, against the same alignment applied afterwards

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`.

**Asked for by Natalia, 31 Dec 2026.** "for the agnostic network can we not integrate the alignment into the training directly"; then, to a proposal and a picture of it, "sure let's try it".

**Approved:** three jobs: stage 474's step on the agnostic network we already have (stage 476, arm F), ONE training with both changes (seed 42, about 1.2 GPU hours, at most 110 minutes), and the scoring of both. Nothing else.

## Known before writing (seed 42, 272 new people)

**Agreement** = share (R2) of one scan's code that a straight line guesses from the other scan's; line fitted on new people only, all 512 numbers alike, both ways averaged. **Reading** = R2 of the 253 FreeSurfer measures, both scans, the paper's reader. **LD** = the draft's fine-detail task (stage 418 L2). **A trip** = stage 474's step: a line from T1's code to FLAIR's and back, each direction multiplied by its squared agreement; no labels.

| | agreement | reading | own parts | faintest third | after one trip: agreement, reading |
|---|---|---|---|---|---|
| usual contrastive (333) | .599 | .268 | .117 | .082 | .676, .250 |
| LD (418) | .344 | .323 | .147 | .102 | .640, .305 |
| shared detail (418, attempt 25) | .392 | .319 | .147 | .099 | .639, .296 |
| **agnostic (476, arm F)** | **.231** | **.322** | **.158** | **.123** | not known |

- **The task decides how well the agnostic network's codes agree.** Its code agrees as well as the numbers it is asked for: .231 and .230 (64 strongest directions .434 and .431). So the task is what is changed here.
- A pull on the codes themselves can be learned by heart: the usual network agrees .93 in its training people, .61 in new people. What was tried in training lowered both agreement and reading, each against its own partner: the other scan's detail as the answer (418, attempt 24), a loss that predicts the other scan's features (265), VICReg in place of the match (267).
- Stage 474: at the same agreement a big match in training added nothing beyond the step; for a direct pull "I expect the same".

## The new network: stage 476's, with two changes

1. **One answer layer for both codes.** Stage 476 has a straight line from T1's code to T1's numbers and another from FLAIR's code to FLAIR's numbers. Number j of T1 and number j of FLAIR are a pair that agrees. Now both codes go through the same line, so the same pattern has to lie in the same place of both codes. Each code still answers for its own scan only.
2. **Weakly shared patterns are asked for more quietly.** Stage 476 asks for pattern j at strength r_j, its correlation between T1 and FLAIR in training people left out. A trip multiplies a direction by its squared agreement. t trips inside the task are therefore the strength r_j^(1 + 2t).

**How far down (t) is not set by hand.** t is the smallest multiple of a quarter trip, up to 4, at which the numbers asked for agree at least as well as the usual network's two codes do, both measured in the people who are neither training people nor scored (about 159; five folds). No label and no reading is looked at. If four trips are not enough: STOP, nothing is trained.

The numbers that hold 99% of the strength are kept (at most 512) and scaled to spread 1 on average, so the task starts as large as stage 476's. Everything else is stage 476's, its programs byte for byte: seed 42, start, scans, moves, look-alike batches of 32, 20,000 steps, the usual match, squared error, weight 4, random filters, the same patterns. The last step counts. The run stops if a loss is not finite or the match among 32 is below a half at step 2,500.

## What is measured

The 272 new people, five folds, 1,000 draws of people (stage 474's). One copy: the intervals cover people, not a second training; two copies differ by .003 to .008 in reading.

**At the same agreement:** a network's trips (0, .1, .25, .5, 1, 2, 4) are points of agreement and reading. The reading at a wanted agreement is found by a straight line between neighbouring points, in every draw.

## Questions, each with its own words

**1. The step on the network we have.** Level: the usual network's agreement as it is.
- (a) Against the usual network as it is: **READS MORE** if at least .015 more, interval above 0; **NOT MORE** if under .015 with the interval's top under .03; else **CAN'T TELL**.
- (b) Against LD with the same step: the words of question 3.
- **OUT OF REACH** if a network does not get to that level with four trips in every draw.

**2. Does the new network, as it is, meet both conditions of the paper?**
- (a) Agreement minus the usual network's: **KEPT** if the interval lies above -.03; **LOWER** if at most -.03 with the interval below 0; else **CAN'T TELL**.
- (b) Reading against the usual network's: the words of 1a.

**3. Main question: built in against afterwards.** Level: the new network's agreement as it is. Its reading minus the old network's at that level.
- **BETTER:** at least .015 more, interval above 0. **WORSE:** more than .005 less, interval below 0. **NO WORSE:** at most .005 less and the interval's lower end above -.015. Else **CAN'T TELL**.
- **NOT ALIGNED** if the new network agrees no better than the old one as it is. **OUT OF REACH** if the old network does not get there with four trips.

**What follows** (more copies are asked for, never started):
- **BUILD IT IN:** 3 says BETTER or NO WORSE, 2a KEPT and 2b READS MORE. Nothing then has to be applied after training. Worth two more copies.
- **NOT ENOUGH BY ITSELF:** 3 says BETTER or NO WORSE, but 2a or 2b does not hold.
- **KEEP THE STEP AFTER TRAINING:** 3 says WORSE or NOT ALIGNED.
- **NO CHOICE FROM ONE COPY:** 3 says CAN'T TELL or OUT OF REACH. The step after training stays, because it needs no new training.

**Described:** own parts and the faintest third, also at the same agreement; T1 alone, FLAIR alone; 64 directions; how alike the two codes are number by number (median correlation, the paper's z1 = z2); a reader learned on one scan type used on the other; how much is shared (stage 474's count); how well the scanner's protocol is told; the numbers asked for, without a network; the task's error in training people and in others.

## Gates (if one fails, nothing is read until it is explained)

1. The numbers taken from stage 476's file have the same strength in both scans, never rising, mean square 1. The new file for the card gives the same numbers on 20 training scans (r at least .99 for every number).
2. The five networks scored before come back: reading and agreement within .002, count within 1. Stage 474's trips come back within .005 (LD, usual and attempt 25 after one trip; small + big along the whole path).
3. The run differs from stage 333's only in its task. Both answer layers are one.
4. A second program (own code for the step, the agreement, the reader and the words) agrees within .002 and in every word.

## Plain explanations, named before the results

1. **It may be the same thing twice.** Asking for the patterns at r^(1 + 2t) and turning a finished code down by its agreement do nearly the same. NO WORSE would then mean "as good, and simpler to use", not "the network learned more".
2. The step after training chooses its penalties on new people's pairs (without labels). The new network never sees them. That favours the step.
3. **What both scans share can be the scanner.** The protocol reading shows it.
4. The measures are FreeSurfer's, made from T1. What only T1 shows counts as reading and lowers agreement, so some loss is expected and is not a fault.
5. Both changes are made at once. This stage can't say which one did it.
6. Agreement is easy to raise (an untrained network reaches .68 after one trip while reading .13). It is always quoted beside the reading.
7. The 272 people have judged many stages.

**Expected (mine):** t between 1 and 2. Question 1: READS MORE; against LD, NO WORSE. The new network's agreement between .50 and .65, number by number about .8 (now .62). Question 3: NO WORSE (55%), CAN'T TELL (20%), WORSE (15%), BETTER (10%).

**Not tested here:** more copies, other studies, 1 mm, the factor implanted in ADNI's scans, taking the appearance out (NP), and the autoencoder with the same task.
