# Stage 490: are the "shared" and the "specific" part of a code what we call them?

Written 31 Dec 2026, before any number of this stage. Time and checksums: `frozen_at.txt`, `frozen.sha256`.
Natalia, 31 Dec 2026: "can you try to also reason about what's going on while keeping the ultimate goal in mind? also consider the shared vs specific parts and if they are as we have labelled thm", then "remember that the invariance is not to scanner", "but scan type".
Lab PC, saved 2 mm networks, no training, no cluster job, nothing copied. Codes in this PC's memory only, deleted after the reading.

## What the labels mean, and how we have used them

- **Shared**, by the theory the draft builds on: everything that BOTH scan types of a person show. That is anatomy, and also the scanner, because both scans come from the same machine. **Specific:** what only T1 or only FLAIR shows.
- **In practice** we call a direction of the code shared when T1's code and FLAIR's code agree on it, and specific when they don't. The alignment step rests on this: it turns down what agrees little.
- These are the same only if a direction with little agreement holds little that both scan types show. This was never tested.

## Networks (step 20,000)

Usual contrastive (333, three copies), + LD (418, three copies), agnostic (476, one copy), alignment built in (481, its code, one copy).
**Nine witnesses that never saw a T1-FLAIR pair,** so they have no reason to favour what both scan types show: ordinary autoencoder (344), autoencoder + own-scan small matches (462), own-scan small matches only (462), three copies each.

## The two parts

Stage 474's paired directions of T1's and FLAIR's codes (lines fitted on the 710 training people; per fold, penalty from the new people of the four other folds). **Agreeing part:** the leading pairs whose correlation in those new people, averaged over 15 neighbours, is at least .5 (then at least half of a direction is common to both codes). **Left-over part:** the code with these directions taken out completely. This is what we call specific. No label is used. Beside it, described: the cut at .3.

## Questions and words, for the left-over part

**1 (main). Does it hold brain detail that both scan types show?** The 253 brain measures come from the T1 scan. So whatever FLAIR's code tells about them is shown by both scan types and is not specific to one. Read: each measure's own part (less five common patterns), usual reader, scored on the 272. **The loss** = R2 from FLAIR's whole code - R2 from its agreeing part alone: what goes when the part called specific is taken away. (Not the left-over's own reading: remains of the agreeing directions could speak there. In the loss they can't.)
HOLDS SHARED BRAIN DETAIL: loss at least .01, interval above 0, every copy above 0. DOES NOT: the interval below .01. Else CAN'T TELL. Beside it: the loss as a share of the whole code's reading; T1 and both scans; the left-over read alone; the same with scanner maker and model taken out of the measures (so that a machine's bias in the measures can't pass for brain); the cut at .3.

**2. How much of it do both scan types show?** The witnesses say who resembles whom in the T1 scans and who in the FLAIR scans (all 272 new people). How strongly the left-over goes with a witness is the sum of all squared covariances between their numbers, estimated without bias from the products between people; five folds and nine witnesses summed. What the agreeing directions tell of the witnesses is taken out of the witnesses first (ridge, fitted on the 710), or remains of the agreeing directions in the left-over would count as shared.
**Low guess = strength with the witnesses of the other scan type / strength with those of the same type,** geometric mean of T1's and FLAIR's left-over (a scan type or witness that is louder cancels). It is the share itself if the other type shows the common content cleanly, or if each thing is wholly common or wholly of one type. **High guess = its square root,** the share if both types show everything common equally badly. In made-up people the truth lies between the two or on one of them (`test490.py`).
MOSTLY SHARED: the low guess's interval above .5. MOSTLY SPECIFIC: the high guess's interval below .5. Else MIXED.
Beside it: the guesses without that correction, for the agreeing part, for the whole code, and for an ordinary autoencoder's whole code (how much of a scan as such both types show); and the same share as the network's own two codes see it (T1's left-over against FLAIR's left-over). If the label were right, witnesses and own codes would both say "little".

**3 (described, no word). Does it carry relations between measures?** Stage 331's graph test from FLAIR's whole code, its agreeing part and its left-over alone.

**In one line.** THE LABEL IS WRONG FOR A PART THAT COUNTS: 1 says HOLDS SHARED BRAIN DETAIL and the low guess's interval in 2 lies above .10. THE LABEL HOLDS: 1 says DOES NOT and 2 MOSTLY SPECIFIC. Else OPEN.

**Described:** the share of the code's variance in each part; the number of agreeing pairs; the pairs' plain correlation.
**Scanner.** The invariance in question is between scan TYPES (Natalia). Both scans of a person come from the same machine, so the scanner counts as shared here, and nothing in this stage tests it.

## Gates; if one fails, nothing is read until it is explained

1. Whole codes give the saved numbers of stages 476, 478, 481 (agreement, reading, own parts) within .003 and stages 433, 482, 488's graph scores within .01.
2. The left-over has no trace of the agreeing directions (scores below 1e-8). A left-over with people shuffled reads below .01. In made-up people whose common share is known, it lies between the two guesses give or take .1.
3. A second program (own pairing of directions, plain ridge, strengths from products between separate halves of the people) falls on the same side of every line that decides the words of 1 and 2, in the agnostic network and LD (seed 42).
4. Nothing with a subject ID or a list as long as a group of people is kept.

## Changed before freezing, before any real number

- Question 2 first asked how well a ridge line tells the left-over from other networks' codes. In made-up people with a true common share of .3 it said .01 to .08: 218 people are too few for such lines. It would have called everything specific.
- Then it compared who resembles whom, without the correction of the witnesses. In a made-up world with nothing shared in the left-over it said .30 to .60, because remains of the loud shared content stay in the left-over. With the correction it says .00 to .02; true shares of .35 and .7 give .14 to .37 and .49 to .70.
- For the same reason question 1 now rests on the loss, and question 3 has no word.
- Rehearsal of everything on two made-up worlds (`trial490.py`, 500 people): where the quiet content is shared to .6, "wrong for a part that counts", .36 to .60; where it isn't and only remains of loud content stay, "the label holds", .01 to .09. The second program agreed in both.

## Expected (mine)

1: HOLDS SHARED BRAIN DETAIL for LD and the agnostic network (75%), usual (50%); a loss of about a quarter of what FLAIR's code reads. 2: low guess about .2, high about .45: MIXED or MOSTLY SPECIFIC. In one line: wrong for a part that counts, LD and agnostic (65%).

## What it can't show

- The witnesses favour what is loud in a scan; faint content counts little in 2. The guesses treat all content as equally loud in both scan types once the overall level is cancelled.
- FreeSurfer measures only part of the brain's detail, and it makes its own errors from T1, which favours T1.
- Shared is not the same as anatomy: the scanner is shared too. 2 can't separate them, 1 does as far as maker and model go.
- One copy of the agnostic network and of 481. The same 272 people as in many stages.
