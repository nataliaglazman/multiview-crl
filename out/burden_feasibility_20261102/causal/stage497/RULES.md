# Stage 497: a brain measure made from FLAIR as a node of the causal graph

Written 31 Dec 2026 before any score of this stage. Frozen: `frozen_at.txt`, `frozen.sha256`.

**Asked for by Natalia, 31 Dec 2026, 16:33 GMT.** "Can we use any FLAIR derived features in the causal graph directly?" (just after, about the cost of alignment: "Could that be because flair reads freeesurfer measures worse? Ie the freesurfer is derived from t1 and not flair").

## Why

All seven brain measures of the graph test are FreeSurfer's, from T1; the "lesion load" too (ST128SV, dark white matter on T1). A reviewer can say that the graphs reward what only T1 shows. One measure made from FLAIR is at hand: UC Davis's volume of white matter lesions, which are found on the FLAIR scan. Their method also uses the T1 scan (to line the scans up and to mark the brain), so it is made mainly, not only, from FLAIR. No other FLAIR-made measure of these people exists here.

## Data (all on this PC, nothing copied)

- The study's 982 people (710 the readers are fitted on, 272 that nothing was trained on), less those without a lesion volume for the very FLAIR scan that we use. Table: `new_data/UCD_WMH_07Dec2026.csv`, matched by person and scan number, rows marked BAD FLAIR left out (stage 173's way). log(ml + .1), less a line on log head size fitted on the training people, as the FreeSurfer volumes.
- Codes at 2 mm, three copies each: usual contrastive (c), new network's code (n) and answers (s), autoencoder (e).

## The test

The graph test with known links (stage 331), twice in the same people: **T1 lesions**, as before, and **FLAIR lesions**, the lesion node replaced by UC Davis's volume. The other six nodes stay. The made-up studies are drawn again from each set of seven. Both scans together; T1 alone and FLAIR alone beside it. 95% intervals from people and copies.

1. **(main) With the FLAIR lesion node, does the new network still draw a better graph than the usual one? n minus c.** BETTER GRAPH: at least +.05 and the interval above 0. WORSE GRAPH: the same the other way. Otherwise NO CLEAR DIFFERENCE. (With all 272 people and the T1 lesion node it was +.073 [+.013, +.134].)
2. **What T1 alone tells about the FLAIR lesion volume** is in both scans. n minus c, R2 of that one measure from T1 alone. SHARED INFORMATION IS LEFT OUT: at least +.03 and the interval above 0. NOT SHOWN: the upper end below +.03. Otherwise CAN'T TELL.

No words: s minus c, n minus e; the score of the measured values with either lesion node; links of the lesion node that are found; how well each scan type reads either lesion measure.

## Gates

1. In all 982 people the earlier scores of copy 42 come back: c .594 and n .662, within .005.
2. The two lesion measures go together (correlation over .4), else the matching is wrong.
3. A second program: the lesion volumes read again by other code (the same people and values), readings by another reader, graphs by another PC: F1 of n and c, three copies, within .003; the same word for 1.

## Limits known now

- One node of seven. The six others still come from T1.
- Fewer people than 272, so wider intervals.

## Expected (mine)

1: NO CLEAR DIFFERENCE 55%, BETTER 44%. 2: CAN'T TELL 50%, LEFT OUT 30%. FLAIR reads the FLAIR lesion volume better than T1 does.
