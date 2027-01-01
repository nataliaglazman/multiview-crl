# Stage 497, second part: FreeSurfer's measures and the FLAIR measure together in one graph

Written 31 Dec 2026, about 16:50 GMT, while the first part (`RULES.md`) was still running and before any of its scores was seen.

**Asked for by Natalia, 31 Dec, 16:46 GMT:** "What about freesurfer and flair?" "Together". Read as: both kinds of measures as nodes of one graph. The first part has six FreeSurfer measures and one FLAIR measure; here all seven FreeSurfer measures stand beside the FLAIR one.

**Data.** As in `RULES.md`: the same 920 people (256 scored), the same codes at 2 mm. The two lesion measures (FreeSurfer's from T1, UC Davis's from FLAIR) correlate at .857.

**Test.** Eight brain nodes. 400 made-up studies are drawn again from the eight measures by the same rule: one measure drives the treatment, another one the outcome. Both scans together; for n and c also T1 alone and FLAIR alone. 95% intervals as before.

1. **(main) Does the new network draw a better graph than the usual one with all eight nodes? n minus c.** BETTER GRAPH: at least +.05 and the interval above 0. WORSE GRAPH: the same the other way. Otherwise NO CLEAR DIFFERENCE.
2. **Can the graph tell the two lesion measures apart?** All true links of a lesion measure to the treatment or the outcome: the share in which only the right lesion measure is linked, minus the share in which only the other one is. For the new network's code: TOLD APART: at least +.25 and the interval above 0. NOT TOLD APART: the interval's upper end below +.25. Otherwise CAN'T TELL. The measured values' own number is the most that can be reached.

**Described only:** the other codes; how alike the two lesion readings are; how well each scan type tells what the FLAIR measure says beyond the T1 one.

**Gates.** (a) This program with the seven T1 nodes gives the first part's scores of n and c, copy 42, within .001. (b) A second program: F1 of n and c, three copies, within .003, and the same word for 1.

**Expected (mine).** 1: NO CLEAR DIFFERENCE 55%, BETTER 44%. 2: NOT TOLD APART 65%: a code reads both lesion measures from nearly the same signs. Measured values: over .5.
