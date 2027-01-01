# Stage 489: do the draft's better graphs survive the draft's own two steps?

Written 31 Dec 2026, before any code or number of this stage. Time and checksums: `frozen_at.txt`, `frozen.sha256`.
Natalia, 31 Dec 2026: "sure", on the question "Do you want me to write the rules and run it, by copying the paper's saved networks and the per-person ADNI files it needs from the cluster to this PC, and deleting them when it's done?" Covered: this one run on the lab PC. No training, no cluster job. **Nothing had to be copied:** the scans, the brain measures (stages 439, 474) and the six networks are already on this PC. Codes stay in this PC's memory and are deleted after the reading.

## Why

The draft "Invariant but Not Sufficient" (short version, Section 7) says that causal graphs drawn from the representations find the true edges with an F1 of .68 with LD, against .58 with InfoNCE. That is LD as it comes out of training (stage 433). The representation the draft recommends (Table 1, bold row) has two more steps: NP (what responds to simulated changes of appearance is projected out) and one trip of the alignment (a line from T1's code to FLAIR's and back). No graph was ever drawn after them; the longer draft says "no projection" under its Table 6. In stage 488 alignment built into another network cost .05 of F1, but there was one trained copy of each network, so training luck was not ruled out. Here each of three copies is compared with itself.

## Known before (all of it)

| three copies, both scans | graph F1 (copies) | agreement | 253 measures |
|---|---|---|---|
| usual contrastive | .584 (.594, .608, .551) | .605 | .266 |
| usual, NP, one trip | not known | .675 | .251 |
| LD | .682 (.684, .688, .675) | .346 | .320 |
| LD, NP | not known | .346 | .316 |
| **LD, NP, one trip (the draft's final representation)** | **not known** | .659 | .295 |
| LD, one trip | not known | .640 | .303 |
| measured values | .934 | | |

- LD minus usual: +.098 [+.042, +.154]; one scan .658 against .587.
- True links found, by the measure that causes them (grey matter, ventricle, lesion load, hippocampus, entorhinal thickness, thalamus, frontal area): LD .61 .89 .91 .39 .33 .53 .54; usual .46 .89 .88 .26 .14 .38 .45.
- Stage 488: the agnostic network .690, the new one with alignment built in .662 (code) and .638 (answers); the hippocampus' links found in .40, .30, .21, though its size was read equally well (R2 .50 to .51). Over the 253 measures the part that five common patterns leave out was read .158, .152, .136. The idea of question 3 comes from there.

## What is run

- **Networks:** usual contrastive (stage 333) and contrastive + LD (stage 418), 2 mm, step 20,000, seeds 42, 1, 2. Codes, NP and trips by stage 478's program: NP from 783 training people's scans, the trip's lines from the 710 training people, their penalties from the new people of the four other folds. No label, and nobody who is scored in a fold.
- **Versions:** usual as it is; usual + NP + one trip; LD as it is; LD + NP; LD + NP + 1/4, 1/2, **1**, 2 trips; LD + one trip.
- **The graph test, unchanged (stages 331, 433):** seven brain measures are read from the code (five folds, 272 people no network saw); in 400 made-up studies one of them drives a made-up treatment and another a made-up outcome; the PC method draws the graph; F1 over the links between brain and table. Intervals: stage 331's (people and copies).
- **Own part of a measure:** what the other six measures leave of it (line fitted on the 710 training people). It is read from the code by the same reader as the measure itself. R2 over the 272 people; 1,000 draws of people and copies.

## Questions and words

**1 (main). Does the draft's final representation (LD, NP, one trip) give better graphs than the usual network as it is?** Both scans. BETTER GRAPH: F1 at least .05 more, interval above 0. WORSE GRAPH: the reverse. Else NO CLEAR DIFFERENCE.

**2. What do the two steps cost?** Final minus LD as it is, copy by copy.
- LOSES SOME: at least .05 less, interval below 0. LOSES A LITTLE: interval below 0, but less than .05. GAINS: interval above 0. NO LOSS THAT COUNTS: the interval holds 0 and lies above -.05. Else CAN'T TELL.
- The same words for each step alone: NP (LD + NP minus LD), and the trip (final minus LD + NP).

**3. Does the trip hit what is specific to a measure harder than the measure as a whole?** From LD + NP to LD + NP + one trip: the share of the mean R2 of the seven own parts that is lost, minus the share of the mean R2 of the seven whole measures that is lost (each mean is taken before the share).
- HIT HARDER: at least .05, interval above 0, all three copies above 0. NOT HIT HARDER: the interval lies below .05. Else CAN'T TELL.

**4. The hippocampus: is it as I guessed?** Same two versions. (a) Its true links are found less often: interval below 0 and all three copies. (b) Its own part is read worse: interval below 0 and all three copies. (c) The own part loses a larger share than the whole: interval above 0.
- AS GUESSED: a, b and c. NOT AS GUESSED: its links are found as often or more often on average, or the own part's change has its interval above -.02. Else CAN'T TELL.

**In one line:** 1 BETTER and 2 NO LOSS THAT COUNTS or GAINS: "the better graphs survive the draft's two steps". 1 BETTER and 2 LOSES: "still better graphs, but the two steps cost part of the gain". 1 BETTER and 2 CAN'T TELL: "still better graphs; what the two steps cost is open". Else: "better graphs are not shown for the draft's final representation".

**Described, no words:** 1/4, 1/2 and 2 trips (F1 beside agreement); LD + one trip without NP; both networks with the same steps; one scan; each measure's reading, own part and links found; how well each reading follows its measure once the other six readings are accounted for (partial correlation), which is what a link rests on.

## Gates; if one fails, nothing is read until it is explained

1. **Codes:** NP takes out as many directions as in stage 478, in every network and scan. Agreement and the mean reading of the 253 measures of the six versions known there come out within .002 in every copy.
2. **Graphs:** usual and LD as they are: F1 of every copy within .01 and the readings of the seven measures within .002 of stage 433's (stage 418's limits, as the codes are made again on another graphics card); measured values' F1 within .001 of .934; a code with shuffled people at most .10.
3. **A second program** (its own NP, trip, reader, PC and words) for usual, LD, LD + NP and the final version: F1 within .002, readings and own parts within .002, every word the same.
4. Nothing with a subject ID or a list as long as a group of people is kept.

## Expected (mine)

1: BETTER GRAPH 65%, F1 about .65. 2: LOSES A LITTLE 40%, NO LOSS THAT COUNTS 30%, LOSES SOME 15%, CAN'T TELL 15%; NP alone NO LOSS THAT COUNTS 85%. 3: HIT HARDER 85%. 4: AS GUESSED 45%.

## What the paper would say (proposals; Natalia decides)

In every case the sentence in Section 7 says that .68 is LD before projection and alignment, and gives the number after them.
- **The graphs survive:** "After projection and alignment the F1 is x (difference to InfoNCE d [low, high])."
- **Part is lost:** the same, and "part of the gain is lost with the alignment". If 3 says HIT HARDER: "Alignment lowers the mean R2 of these measures by a%, but that of what is specific to each of them by b%, and the edges rest on the latter."
- **Not shown after the steps:** "After projection and alignment the advantage is no longer established (x; d [low, high])", and the advice to estimate graphs from the representation before the alignment.

## Limits known beforehand

- The trip only turns directions down. Turning down a code's faint directions without looking at the other scan read nearly the same in stage 474. So a cost found here is the cost of this step; it isn't shown that agreement itself is the reason.
- That links rest on what is specific to a measure is partly arithmetic: PC asks what is left after the other measures. The open part is whether the trip takes that away.
- Made-up treatments and outcomes, seven measures, 2 mm, and the same 272 people as in many stages.
