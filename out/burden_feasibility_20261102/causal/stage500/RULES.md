# Stage 500: would a network know more if it were asked for patterns chosen region by region?

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`.

**Asked for by Natalia, 31 Dec 2026, 19:15 GMT.** "Yes run all three plus the 1mm networks". This is the second of the three checks: "the region-by-region task by formula", inside `burden-s355-recount2`, without any training. No label and no scanner information is used to make the numbers.

**Why.** Joined with the new network, the 16 region networks add shared detail (stage 492: +.019 [.011, .027] at the same agreement). A network can only learn what it is asked for, and the new one does no better than the formula behind its task (stage 493). So the cheapest way to see whether one network could hold what the regions know is to change the formula and score its numbers. That takes minutes and no training.

## The lists of numbers

All from the same 2 mm scans and the same twelve random filters and brightness at the same places as the present task. A list has at most 512 numbers a scan type, because a network with 512 units can't say more.

- **E, the present task** (stage 481): the T1-FLAIR pairs choose the shared patterns over the whole brain at once. 292 numbers.
- **R, region by region:** the pairs choose in the same way, but inside each of the 16 regions by itself (stage 305's regions; a place outside them goes to the nearest one). Each number is as loud as its two scans agree in people left out. All regions' numbers form one list, which is turned down by stage 481's rule until it agrees as well as the present task had to (.506 in the 159 people who were neither trained on nor scored). If there are more than 512, the 512 loudest mixtures are kept, the same mixtures for T1 and FLAIR.
- **E+R:** both side by side at equal weight, then the 512 loudest mixtures (each mixture's largest weight is positive). This is what a network would be asked for.
- **E+E', the fair control:** E' is the present task made from another draw of the twelve random filters (stage 476), turned down by the same rule. Any second list adds something; only what E+R has beyond E+E' comes from the regions.
- **R64 and E+R64,** described only: the same with 64 smaller regions (stage 330's).

## Questions

Stages 481's and 492's programs: the same 272 people, folds, 1,000 draws, reader, 253 measures, agreement and step. The reader treats every list as 512 numbers a scan type, however many it has, as stage 481 did. "At the same agreement": the list that agrees less is taken along stage 474's step until it agrees as much as the other.
Each comparison has two halves: (i) the usual reader; (ii) the other scan type's reader (fitted on one scan type, used on the other), because detail of one scan type can hide under the same agreement (stage 492).

- (i) **MORE:** at least .015 more, interval above 0. **NOT MORE:** under .015 and the interval's top under .03. Else **CAN'T TELL**.
- (ii) **SEEN:** at least .0075 more, interval above 0. **NOT SEEN:** under .0075 and the interval's top under .015. Else **CAN'T TELL**.

**1. Main: does E+R know more than E?** Both halves.
**2. Is it the regions?** E+R minus E+E', usual reader, same agreement. **THE REGIONS:** at least .005 more, interval above 0. Else **NOT SHOWN**.
**3. R by itself against E.** Both halves. Described; no effect on what follows.

| 1 (i) | 1 (ii) | 2 | What follows |
|---|---|---|---|
| MORE | SEEN | THE REGIONS | **WORTH ONE TRAINING:** Natalia is asked |
| MORE | SEEN | NOT SHOWN | **MORE FILTERS, NOT REGIONS:** a task from two draws of filters would do as well. Natalia is asked |
| NOT MORE | any | any | **TOO LITTLE:** a network asked region by region would not know clearly more. Nothing is trained |
| anything else | | | **CAN'T TELL** |

None of these words starts a training.

**Described only:** how much the pairs share in each region; own parts and the faintest third; T1 alone and FLAIR alone; 64 regions; how much of the numbers' loudness the 512 mixtures keep; the scanner's protocol; and, on the same scale, stage 492's join of the new network with the region networks (N+P).

## Gates (if one fails, nothing is read until it is explained)

1. The raw numbers are the present task's: E made again from them equals stage 481's numbers in 20 training people (r at least .999 for every number).
2. E scores as before (.308 reading, .645 agreement; within .002).
3. Every place belongs to exactly one region; a join holds its two lists at equal weights; T1's and FLAIR's numbers of a list are equally loud.
4. The pairs of a region, mixed up on purpose (each T1 with another person's FLAIR), share almost nothing (under 10% of what the true pairs share).
5. A second program builds R, E+R and E+E' again from the regions' numbers, counts agreement, step and both readers with stage 492's second program, and says the same words (every value within .002).
6. No output that leaves the cluster holds a row a person or a subject ID.

## Plain explanations, named before the results

1. More numbers or more filters, not regions: question 2.
2. The same 272 people as in all earlier stages; they have been looked at often.
3. The region networks saw 1 mm scans, and learned their own filters. If the regions' formula adds nothing, fixed filters may be too weak, and the regions may still help a network that learns. So TOO LITTLE closes this task, not the idea of regions.
4. One draw of E's filters and one of E'.
5. The patterns of neighbouring regions overlap (brain size is in all of them), so what every region shares becomes louder in R than in E.

**Not tested here:** 1 mm scans, other studies, bias, graphs, rescans, a trained network.

## Expected (mine, before anything was made)

- R agrees like E by construction (.64 to .66) and reads .300 to .315.
- 1 (i): E+R minus E +.006. NOT MORE 75%, CAN'T TELL 15%, MORE 10%. 1 (ii): NOT SEEN 60%, SEEN 25%.
- 2: E+R minus E+E' +.003; THE REGIONS 30%.
- So TOO LITTLE 75%.
