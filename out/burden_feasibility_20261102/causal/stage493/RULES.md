# Stage 493: does the new network gain from 1 mm scans?

Written 31 Dec 2026 before any number of this stage was made. Frozen: see `frozen_at.txt`.

**Asked for by Natalia, 31 Dec 2026.** "Wait we haven't run 1mm versions of the new contrastive alignment with fine task model?", then, 14:48 GMT, "And do both", on the question that ended: "2. Train one 1 mm copy of the new network in one new cluster job, using at most 9 hours on one graphics card."

**Approved:** one new cluster job, one copy, at most 9 hours of one graphics card. Part 1 below needs no new job and no graphics card; it runs inside `burden-s355-recount2`, Natalia's job that is up and idle.

## Why a check comes first

The new network (stages 481, 486, 487) says 292 numbers about each scan, and these answers are used as its code. In people it never saw, its answers do as well as the same numbers worked out from the scan by the formula, and no better: agreement .641 against .645, reading .307 against .308 (stage 486, seed 42). So a 1 mm copy can only know more if the numbers it is asked for at 1 mm know more. That can be found out without training, in minutes instead of about 8 hours of a graphics card.

## Part 1: the check, no training

**The numbers.** As in stage 476: twelve small random filters on the scan, sign dropped, averaged nearby, and the brightness. The T1-FLAIR pairs of the 1,121 training people choose which mixtures of them are asked for; each is as loud as the two scans agree on it; then all are turned down by stage 481's rule until they agree as well as the usual network does (.506 in the 159 people who are neither trained on nor scored). No label is used. All are made from the 1 mm scans (`bank_n4_192`, the same people in the same order).

| set | what is asked |
|---|---|
| A, as at 2 mm | stage 476's numbers, from the scan averaged to 2 mm |
| B, finest filters added | A, and the four smallest filters on the 1 mm scan itself |
| C, less averaging added | A, and the same numbers averaged over half the distance (2.5 mm instead of 5 mm). Needs no 1 mm scan |
| D, both added | A, B's and C's numbers, and the finest filters averaged over half the distance |

Twelve filters on the 1 mm scan, as at 2 mm, would take about 10 hours of training; four fit in the 9 hours. No other set was tried or will be tried in this stage.

**Scored** as in stages 481, 486 and 487, in the 272 new people: agreement (how well one scan type's numbers are guessed from the other's, R2) and reading (mean R2 of 253 FreeSurfer measures, both scans). Two sets are compared at the same agreement: the one that agrees less is taken along stage 474's step until it agrees as well.

**Questions**

1. **Does the finer task know more?** D minus A, reading. MORE: at least +.015 and the 95% interval above 0. NOT MORE: below +.015 and the interval's upper end below +.030. Otherwise CAN'T TELL.
2. **Does that take 1 mm scans?** D minus C, reading. ADDS: at least +.005 and the interval above 0. Otherwise NOT SHOWN.

**What follows**

| 1 | 2 | |
|---|---|---|
| MORE | ADDS | **TRAIN ONE COPY AT 1 MM**, with D (part 2) |
| MORE | NOT SHOWN | **THE FINER TASK NEEDS NO 1 MM SCANS**: a 2 mm copy with C is the cheaper way to the gain. That is another training: Natalia is asked |
| NOT MORE | any | **A 1 MM COPY WOULD KNOW NO MORE**: nothing is trained before Natalia has seen this and says so |
| CAN'T TELL | any | **CAN'T TELL**: the same |

**Described only:** B minus A and C minus A; own parts and the faintest third; T1 and FLAIR alone; how much the two scans share in training people left out; how well the scan's protocol is told; the usual network at 1 mm; the new network's answers at 2 mm.

**Gates.** If one fails, nothing is read until it is explained.

1. Stage 481's own numbers score as they did (.308, .645; within .002).
2. Set A, from averaged 1 mm scans, scores like them (agreement within .03, reading within .010).
3. The version for the graphics card gives the same numbers from the scans themselves (12 training people, r at least .99 for every number).
4. A second program makes three people's numbers again with scipy from these rules, counts agreement, step and reading with stage 481's second program, and says the same words (every value within .002).
5. No output that leaves the cluster holds a row a person or a subject ID.

**Limits known now.** The same 272 people as in every earlier stage: they have been looked at often. One draw of the filters. Many FLAIR scans have 5 mm slices, so detail of 1 mm that both scans show may be rare.

## Part 2: the training, only after TRAIN ONE COPY AT 1 MM

One copy, seed 42: stage 421's 1 mm trainer and network (five convolutions, 512 units, 20,000 steps, moves of up to 3 mm and 3 degrees), stage 481's one answer layer for both scan types, set D's numbers, no small matches. Its answers are the code. Its own rules, with the thresholds of stage 487, are written and frozen before the job is sent, and it stays within the 9 hours.

## Expected (mine, before anything was made)

- Question 1: NOT MORE 55%, CAN'T TELL 20%, MORE 25%. A finer task brings less than it seems, because the pairs already turn down what the scans do not share.
- Question 2: NOT SHOWN 75%, because of FLAIR's thick slices.
- C gains more than B.
