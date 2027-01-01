# Stage 491: do the better graphs hold in three copies of the new network?

Written 31 Dec 2026, before any number of this stage. Time and checksums: `frozen_at.txt`, `frozen.sha256`.
**Asked:** Natalia, 31 Dec 2026: "Can we run causal discovery on this new network", after hearing that its two further copies hold (stage 487) and that checking them here means copying two network files, no patient data, from the cluster. Lab PC, saved 2 mm networks (step 20,000), no training, no cluster job. Codes in this PC's memory only, deleted after the reading.
**Not covered:** the real markers (blood tests and tau scans). They need the per-person ADNI files on this PC a second time; asked separately.

## Networks, three copies each (seeds 42, 1, 2)

| letter | network |
|---|---|
| **s** | **new network (481, 487), its answers:** 292 numbers a scan, T1 and FLAIR agree .641 |
| **n** | new network, its code: 512 numbers, agree .514 |
| c | usual contrastive (333), .605 |
| e | ordinary autoencoder (344) |
| q | LD, the hand-made fine detail as it is (418), .346 |
| f | LD after projection and alignment, the draft's final version (stage 489), .660 |
| g | agnostic fine detail without alignment (476), one copy, only to check the programs |

## The test

Stage 331's, by stage 489's program: seven brain measures are read from the code; 400 made-up studies with known causes; PC in the 272 people no network saw; F1 of the links found. Both scans count; one scan at a time is described.

## Known before

First copy of the new network (stage 488): answers .638, code .662. Copies 42, 1, 2 of the others: usual .594, .608, .551; autoencoder .542, .505, .531; LD .684, .688, .675; LD final .626, .650, .645. Not known: any graph of the new network's copies 1 and 2.

## Questions and words

**1 (main). Better graphs than the usual network?** For the answers (s - c) and by the same words for the code (n - c). **BETTER GRAPH:** F1 at least .05 more, 95% interval (people and copies) above 0. **WORSE GRAPH:** the mirror image. Else **NO CLEAR DIFFERENCE**, which is not "the same".
The first copy's score was known, so beside it: **IN THE NEW COPIES TOO** if copies 1 and 2 are on average at least .05 above the usual network's copies 1 and 2 and each is above its partner; else **NOT IN THE NEW COPIES**.
**2. Than the autoencoder?** The same words (s - e, n - e).
**3. As good as the draft's method?** Answers against the draft's final version (s - f), code against LD as it is (n - q). Stage 489's words for a cost: **GAINS** (interval above 0), **LOSES SOME** (at least .05 less, interval below 0), **LOSES A LITTLE** (less, interval below 0), **NO LOSS THAT COUNTS** (interval above -.05), else **CAN'T TELL**.
**4. What do the answers lose against the code (s - n)?** The same words.

**In one line.** s says BETTER GRAPH and IN THE NEW COPIES TOO: "better graphs, from its answers too". Else n says both: "better graphs from its code, not shown for its answers". Else: "better graphs are not shown for the new network".

**Described:** one scan at a time; how often the true links of each measure are found (the hippocampus lost most in stage 488's one copy); own parts; copies.

## Gates; if one fails, nothing is read until it is explained

1. The known graph scores above, and g's .690, come back within .01 (s and n of the first copy too; here the answers are scaled over the 710 training people on this PC, there over 1,121); agreement and reading of the 253 measures of s, n, c, q in every copy within .005 of stage 487's.
2. Measured values give .934 within .001; people shuffled give at most .10.
3. A second program (own answers from the network files, the second reader and PC of stages 433 and 488, own intervals and words) gives F1 within .002 for s and n in all copies, and the same words.
4. No subject ID and no list as long as a group of people in anything kept.

## Expected (mine)

s about .64, n about .66 in the new copies. 1: answers NO CLEAR DIFFERENCE (55%), because the usual network's copies differ among themselves by .06; code BETTER GRAPH (70%). 2: BETTER GRAPH for both (95%). 3: answers NO LOSS THAT COUNTS (65%), code CAN'T TELL (60%). 4: CAN'T TELL or NO LOSS THAT COUNTS.

## What it can't show

Made-up studies on real people's measures, not real causes. The same 272 people have judged many stages. Nothing about disease markers.
