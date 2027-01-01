# Stage 502: how little can the formula be told?

31 Dec 2026, lab PC, no training. Rules frozen 19:57 GMT (`RULES.md`, `frozen_at.txt`: two changes, both before any result was opened). All gates pass; a second program agrees in every word and in 28 of 28 "kept or not". Full tables: `back/answer.txt`.

Asked by Natalia: "How agnostic is our formula? Is there a way to make it more agnostic?"

## In one line

**On real scans the formula needs its first step (turning a scan into local texture numbers with random filters); without it the lead over the contrastive network is gone. The sizes of the filters seem to matter little, but a small cost can't be ruled out. Where the truth is known (vectors, landscapes, simulated scans), the formula with nothing set by hand keeps what a contrastive network loses, in all three settings.**

## Real scans, at the same T1-FLAIR agreement (272 new people)

| at agreement .605 | reading of the 253 measures | graph, F1 (at .514) |
|---|---|---|
| usual contrastive network | .266 | .584 (its own .605) |
| formula on the scan's own voxels, no filters | .245 | .504 |
| formula with our filters (three draws) | .310 | .639 |
| formula with filters of random sizes (three draws) | .304 (.310, .313, .290) | .638 |

1. Voxels against our filters: **COSTS**, -.065 [-.077, -.054].
2. Voxels against the usual network: **NOT AHEAD**, -.021 [-.034, -.005]. The lead hangs on the filters.
3. Random sizes against our filters: **CAN'T TELL**, -.006 [-.022, +.005]. Two draws as good, one .023 lower. That one happened to have no filter of the finest gap (looked up afterwards; one draw).
4. Graphs, voxels against our filters: **WORSE GRAPH**, -.136 [-.200, -.072].

Not turned down at all, our filters read .325 and give F1 .675, the best of all, but T1 and FLAIR agree only .264.

## Where nobody made it to work

"Free": the view's own numbers, every pattern above chance, not turned down. "Ours": as on the real scans (99% of the strength, turned down by t = 1.25).

| setting | what the match leaves out | contrastive networks | free | ours |
|---|---|---|---|---|
| vectors (Figure 1) | seven weak factors | 3 of 7 | **all 7, in 10 of 10 draws** | 2 of 7 |
| landscapes (Figure 2), 5% | disc; stripes | 4; 6 of 10 | **10; 9 of 10** | 10; 0 of 10 |
| landscapes, 2% | disc; stripes | 0; 0 of 10 | 0; 0 of 3 | 0; 0 of 3 |
| simulated scans (E.3) | the spot (R2, T1 / FLAIR) | .00/.04 and .00/.24 (two starts; with the second question .51 to .56 / .76 to .80) | **.69 / .76** | .73 / .78 (three draws alike) |

- With our filters, chance cut and no turning down, the landscapes at 5% are 10 and 10 of 10 and the spot 3 of 3.
- It is the turning down and the 99% cut that lose weak things, not the search for shared patterns. On vectors (weak factors kept of 7): neither 7, only turned down 6, only cut 4, both 2. With our filters the stripes are lost only when both are used (0 of 10; otherwise 10 of 10).
- The formula saw 1,121 pairs of vectors or landscapes; the networks 256,000 and 1.6 million.
- **The price on the landscapes:** the free formula also lets in each picture's own contrast and brightness (R2 .77 and .66; .92 and .89; contrastive codes .51 and .01; .44 and .13). On vectors it doesn't (.01).
- With shuffled partners the chance cut keeps nothing. The 99% rule keeps everything: it has no floor, and is only safe where a lot is shared.

## What this says about the formula

| | before | now |
|---|---|---|
| filters | set by hand | needed on real scans; sizes can be drawn at random, but should include fine ones |
| how many patterns | 99% of the strength, at most 512 | "above chance" does it, and is safer |
| how much weak patterns are turned down | t = 1.25 or the usual network's agreement | can't go: it is the choice between agreement and faint content. On real scans not turning down reads best (.325) but T1 and FLAIR then agree only .264 |
| labels, regions, training | none | none |

- The formula is regularised canonical correlation (CCA) of random features; that was published in 2014 (Lopez-Paz et al.). Natalia turned down CCA on a network's code after training in November. The report has to name it.
- **For the paper:** what a contrastive network loses is in the pairs all along, and a rule without labels finds it. So the loss drops it, not the data. That is the formula's best use there: evidence and a strong reference, beside a trained fix.

## Expected against found

Right: 1 (COSTS), vectors F and O, landscapes F, simulated O. Wrong: 2 (I expected STILL AHEAD, 60%), 3 (DOES AS WELL, 85%), 4 (CAN'T TELL), simulated F (I gave it 35%).

## Limits

- Which part of the first step matters on real scans (averaging nearby, or dropping the sign) is not tested. Voxels were not averaged.
- "Our filters, chance cut" was not scored on real scans; on voxels the chance cut and the 99% cut give the same reading (.255, .250, not turned down).
- Straight lines, one template. 783 training people here. The 272 have judged many stages.
- Vectors suit the formula: there everything shared is a straight line.
- One fit on the simulated scans for the free version.

## Files

`free502.py` (formula, readings), `recount502.py` (second program), `answer502.py` (gates, words), `pc502.sh made|real|score|keep|wipe`, tests `test502.py`, `test_again502.py`. The private folder in this PC's memory (3 GB, rows of people) was deleted after `keep`.
