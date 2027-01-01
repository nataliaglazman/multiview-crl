# Stage 502: how little can the formula be told?

Written 31 Dec 2026 before any number of this stage was made. Frozen: `frozen_at.txt`, `frozen.sha256`.

**Asked by Natalia, 31 Dec 2026, about 19:30 GMT:** "How agnostic is our formula? Is there a way to make it more agnostic?" Lab PC only; no training; no cluster job; nothing per person is copied.

## What is still set by hand in the formula (stages 476 and 481)

| | now | freer version tested here |
|---|---|---|
| 1. what a scan is turned into | twelve small random filters of three set sizes, sign dropped, averaged nearby, and the brightness | **V**: the scan's own voxels, nothing worked out. **S**: filters whose sizes and averaging are drawn at random too |
| 2. how many shared patterns are kept | those that hold 99% of the strength, at most 512 | all that T1 and FLAIR agree on more than by chance |
| 3. how much weakly shared patterns are turned down (t) | until the two scans agree as well as in the usual contrastive network | not at all (t = 0), or to any wanted agreement |
| 4. straight lines, scans lined up to one template | | not tested: said as a limit |

Not set by hand already: which patterns are kept (the pairs choose), how strongly the search is held back (people left out). No label is used. Known: another draw of the filters gives the same (stage 476: shared 184 and 185, reading .318 and .323); finer and less averaged filters add .009 (stage 493).

## Part 1. Real scans, 2 mm

Stage 495's set-up as it is: weights fitted on the 783 training people whose scans are on this PC, scored in the 272 people nobody trained on. Versions: **P**, the present filters (three draws); **V**, voxels (one); **S**, random sizes (three draws; gap between a filter's weights 1 to 4 voxels, averaging 1 to 4 voxels wide, both drawn evenly; blur before it .7 times the gap less one, as now). **c**, the usual contrastive network (three copies).

All are compared **at the same agreement** between T1 and FLAIR, by the choice of t alone (no label): **.605**, the usual network's own, and **.514**, the new network's code, where stages 491 to 498 found the better graphs. Kept patterns as now (99%, at most 512).

1. **(main) V minus P, reading of the 253 measures at .605.** DOES AS WELL: at most .005 lower and the interval's lower end above -.015 (stage 476's line). COSTS: more than .005 lower with the interval below 0. Otherwise CAN'T TELL.
2. **V minus c, reading, at .605.** STILL AHEAD: at least +.015 and the interval above 0. Otherwise NOT AHEAD.
3. **S minus P, reading, at .605.** The words of 1.
4. **V minus P, graphs (stage 331's test, F1) at .514.** DOES AS WELL: lower end above -.05. WORSE GRAPH: at least .05 lower and the interval below 0. Otherwise CAN'T TELL.

Described: the other level for each; P and S minus c; everything at t = 0; row 2 of the table (patterns kept by chance level).

## Part 2. The same formula where nobody made it to work: the draft's other three settings

- **F, the free formula:** V (the view's own numbers), all patterns above chance, t = 0. Nothing is set by hand.
- **O, ours as on the real scans:** present filters (vectors have no neighbours, so their own numbers), 99%, t = 1.25.

Above chance: a pattern's agreement in people left out is higher than the highest one found when partners are shuffled (largest of three shuffles, same steps).

| setting | pairs the formula is fitted on | what the match leaves out | contrastive networks, known |
|---|---|---|---|
| **Vectors**, 30 strong factors (Figure 1) | 1,121, ten draws | seven weak factors | keep 3 of 7; view-specific numbers .06 |
| **Landscapes**, eight shared factors (Figure 2) | 1,121, ten draws at 5%, three at 2% | disc or stripes at 5% of their contrast; and at 2% | 4, 6, 0, 0 of 10 |
| **Simulated scans** (Appendix E.3) | their 2,000 training people | the spot | .00 / .04 and .00 / .24 (T1 / FLAIR) |

1,121 is the number of training people of the real scans; the networks saw 256,000 pairs of vectors and 1.6 million scenes. Readers are the draft's: vectors, Figure 1's straight line; landscapes, stage 332's; simulated scans, stage 326's with the code as one block. Kept: R2 of at least .40, on landscapes and simulated scans from each view.

**Words, for F and for O in each setting:** KEEPS IT: at least 9 of 10 draws (vectors: all seven weak factors; landscapes at 2%: three of three; simulated scans: V's one fit, or three of three filter draws). SOMETIMES: at least one. LOSES IT: none.
Described: the other six mixtures of numbers, cut and t; view-specific content (vectors: the 20 numbers of each view; landscapes: each picture's own contrast and brightness, also in the contrastive codes); the other factors.

## In one line

| 1 | 2 | |
|---|---|---|
| DOES AS WELL | STILL AHEAD | the filters can go: the scan's own voxels are enough |
| COSTS or CAN'T TELL | STILL AHEAD | the filters help on real scans, but the lead over the contrastive network doesn't hang on them |
| any | NOT AHEAD | on real scans the lead hangs on the filters |

and: "the formula with nothing set by hand keeps what the match leaves out in N of 3 other settings" (F: KEEPS IT; landscapes count when both factors at 5% do).

## Gates. If one fails, nothing is read until it is explained.

1. P's first draw at t = 1.25 repeats stage 495's k: agreement .669, reading .301, F1 .589, each within .003. The usual network repeats stage 491: .605, .266, .584 within .005.
2. Agreement is within .005 of the wanted level for every version and copy.
3. Codes given to other people: F1 at most .10. Formula fitted on shuffled partners (V, vectors): no weak factor kept.
4. The landscapes' held-out scenes have the recorded checksums; the contrastive codes there give 4, 6, 0 and 0 of 10 again.
5. A second program (numbers by scipy, other routines for the fit, the second reader and PC): F1 and readings of V and S's first draw within .003; in part 2, for all vectors, two draws of each landscape at 5% and V on the simulated scans, the same kept or not and R2 within .01; the same words.
6. What is kept holds no subject ID and no list as long as a group of people.

## Limits known now

- The formula is regularised canonical correlation (CCA) of the two scans' numbers. In November Natalia turned down CCA **after training, on a network's code**, as the method. This one works on the scan itself, but it is the same family, and the report has to say so.
- Only straight lines, and scans lined up to one template: a pattern is a pattern at a place. The landscapes' things move about; that is the harder test.
- The 272 people have judged many stages. 783 training people here, not 1,121.
- "Nothing set by hand" still leaves the kind of formula, five folds, and equal spread of every number.

## Expected (mine, before anything was made)

1: COSTS 60%, DOES AS WELL 15%. 2: STILL AHEAD 60%. 3: DOES AS WELL 85%. 4: CAN'T TELL 50%.
Vectors: F KEEPS IT 85%; O LOSES IT 80% (turning down by 1.25 with 99% kept should drop most weak factors: with 30 strong ones they hold too little of the strength). Landscapes at 5%: F KEEPS IT 60%, O 45%. Simulated scans: F KEEPS IT 35%, O 50%.

## Amendment 1, 31 Dec 2026, 21:32 GMT: the check with shuffled partners (gate 3)

The run stopped at this gate. Only the gate's own numbers were opened; every other result is still closed.

- **What it said:** fitted on vectors with shuffled partners, the formula with the chance cut keeps 0 numbers, so no weak factor, as it should. With the 99% cut it keeps all 57 of 57 numbers, and everything can be read.
- **Why:** when nothing is shared, all strengths are about equally close to zero, so 99% of them is nearly all of them, and the code is the view's own numbers, turned. Nothing about the partners leaks; no information was found where there is none.
- **Now:** the gate looks at the versions with the chance cut, for which it was written ("all patterns above chance"). That the 99% rule has no floor is reported as a result: it holds only where the two views share a good deal, as T1 and FLAIR do (the fits' shared amount is 97 to 138 on the real scans and .03 with shuffled vectors).

Everything else is unchanged.
