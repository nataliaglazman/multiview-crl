# Stage 482: causal graphs with blood markers and PET for the agnostic fine-detail network

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`.

**Asked:** Natalia, 31 Dec 2026, about 09:05 GMT: "can we also run causal discovery with the agnostic fine detail code with biomarkers? and compare it with contrastive and autoencoders before the fine detail". Saved codes, one processor job. No training, no graphics card, no commit, nothing deleted.

**The question.** Stage 476's network chooses its own fine detail: the patterns that T1 and FLAIR share, not patterns that we picked. Does its code give better causal graphs than the plain contrastive network and the plain autoencoder, and what do the graphs with real markers look like?

## Networks: 2 mm, 512 numbers a scan, step 20,000

| letter | network | copies | saved by |
|---|---|---|---|
| **g** | contrastive + agnostic fine detail | **one** (seed 42) | 476, arm F, as it is (without the alignment step) |
| **c**, **e** | contrastive, autoencoder, before any fine detail | three (42, 1, 2) | 333, 344 |
| q, r | contrastive, autoencoder, each with the hand-made fine detail; **beside** | three | 418 |

**Main comparisons: g - c and g - e.** Stages 433 and 434 tested c, e, q and r; their programs run again, byte for byte, with g added. The single copy of g stands in all three places where they expect three copies. In B and C the intervals cover the people and the luck of the other network's three trainings. In A they cover the people only, so there g must also beat each of the other's copies. **No interval covers the luck of g's own training.** "Both scans" (T1 and FLAIR side by side) counts; one scan at a time is a second reading and changes no word.

## Known before

- Stage 433, graph with known answer (F1, both scans / one scan): measured values .934; c .584 / .587 (copies .594, .608, .551), e .526 / .408 (.542, .505, .531), q .682 / .658, r .690 / .638.
- Stage 433, mean R2 of the five markers: c .172, e .184, q .211, r .199. Linked beyond age and sex after correction: c and e to none, q to entorhinal tau only.
- Stage 434, false links left beside the code (30 / 60 components): c .74 / .46, e .60 / .48, q .59 / .42, r .57 / .42. Real graphs in 177 people: no direct link from a blood marker to the brain in c, e, q or r after correction; no difference between networks shown.
- g reads the 253 FreeSurfer measures as well as q (.322, .323; c .268). It reads each region's own part better (.158, .147; c .117). Its T1 and FLAIR codes agree less (.231; q .344, c .599).
- **Not known:** any graph and any marker for g.

## A. Main: graphs whose true links are known

Stage 331's test as stage 433 ran it: seven brain measures read from the code, 400 made-up studies whose causes are known, PC with Fisher's z at .05 in the 272 people no network saw. Score: F1 of the links between brain and table.

- **BETTER GRAPH:** at least .05 more, 95% interval above 0, and more than each of the other network's three copies.
- **WORSE GRAPH:** the mirror image. Else **NO CLEAR DIFFERENCE**, which is not "the same".

## B. The real markers, one at a time

Plasma p-tau217, Abeta42/40, NfL, tau PET of the entorhinal cortex and of the meta-temporal region (stage 433's people, readers and folds).

- **B1. How well is each read?** R2 in people no network saw. Word from the mean of the five: **REAL DIFFERENCE** (at least .02, 95% interval on one side of 0), **NO DIFFERENCE THAT COUNTS** (the whole interval within .02), else **CAN'T TELL**. One marker gets a star at 99%.
- **B2. Is the code linked to the marker beyond age and sex?** Unseen people only, 20,000 shuffles. **LINKED:** p below .05 after Holm's correction for 5 markers x 8 networks (stage 433's seven and g). Again with site and scan settings taken out. One copy gives this test less than three do, so for g "not linked" says even less than for the others. It never means "no link".

## C. One graph: markers, brain and cognition

Stage 434's graph: age, sex, APOE4, Abeta42/40, p-tau217, NfL, cognition, and the whole code as one node (30 components). Main set: 177 people no network saw.

- **C1. Known answer.** Two made-up variables share one brain measure and nothing else. How often do they stay falsely linked beside the code? Fewer is better. **REAL DIFFERENCE** only if stage 434's word (at least .05, interval on one side of 0) holds with 30 **and** with 60 components, the same way round. If only one says so: **HANGS ON THE NUMBER OF COMPONENTS**. In stage 434 that number turned one comparison round.
- **C2. The real graph.** Which markers keep a direct link to the brain (**DIRECT**: largest p over all sets below .05 after correction for the markers x 8 networks), which marker pairs stay linked given the brain, and do the networks differ (stage 434's words)? Nobody knows the true graph of real people, so **a link found in one network and not in another is no sign that either is right**. No arrows are claimed.

## D. The marker beside the seven measures (described, no word)

Stage 433's part C: how often, in 400 subsets, PC links each marker to each of the seven measures as the code reads them, beside the same from FreeSurfer's values. That is agreement, not accuracy.

## In one line

"The agnostic code gives better causal graphs than X" only if A says BETTER GRAPH against X. B, C and D say whether it shows in real markers too. More copies would be asked for, never started.

## Gates: if one fails, nothing is read until it is explained

1. g's file: seed 42, step 20,000, 512 numbers, the 1,552 people in the same order. The programs of stages 433 and 434 are as frozen, and so are the files that they checked.
2. c42 and e42 made again from their files give stage 433's saved pieces (graph scores, seven measures, marker readings, marker nodes) within 1e-6, and the R2 of shuffled markers within .001 (the rehearsal showed why: rounding can tip the reader's choice between two useless settings); the link tests of the seven old networks and stage 434's known-answer numbers of all old networks come out again; so does c42's real graph.
3. Stage 433's own gates (shuffled people, shuffled markers) and stage 434's (test fair, shuffled brain) pass with g among the networks.
4. Second programs: `again433.py` and `again434.py` with g added, by their own limits; and the graph scores of g, c42 and e42 counted by another reader and another PC within .002.
5. No subject ID in anything that leaves the cluster.

## Plain explanations, named before the results

1. **A better reading of brain size is enough.** A code that reads the seven measures better gives better graphs. That says nothing about disease.
2. **One copy.** The plain contrastive network's three copies lie .06 apart in A. A gap of that size could be luck.
3. **Two codes in one.** g's T1 and FLAIR codes agree less, so side by side they hold more different numbers. That is an advantage of "both scans" and not a fault. One scan alone shows how much hangs on it.
4. **Few people.** 177 to 272 people miss many true links.
5. The same people have judged many stages. The markers are new for g; the people are not.
6. Markers were taken up to a year (B, D) or two years (C) from the scan, at sites with their own patients and scanners.

**Expected (mine):** A: BETTER GRAPH against c (75%) and e (90%), about as good as q. B1: +.02 to +.04 on both, CAN'T TELL more likely than not. B2: g linked to one to three markers. C1: fewer false links with 30 components, not with 60, so it hangs on their number (60%). C2: no direct link from a marker to the brain after correction (70%); Abeta42/40 - p-tau217 and p-tau217 - NfL stay linked (90%); no difference between networks shown (90%).

**Not tested here:** the aligned versions of g (stage 474's step, stage 481's network), 1 mm, other studies, arrows, and an autoencoder with the agnostic task.
