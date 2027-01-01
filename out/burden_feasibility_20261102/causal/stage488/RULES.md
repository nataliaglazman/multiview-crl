# Stage 488: causal graphs with biomarkers for the new network, whose alignment is built in

Written 31 Dec 2026, before any number of this stage was made. The time of freezing is in `frozen_at.txt`.

**Asked:** Natalia, 31 Dec 2026: "sure", on the question "Do you want me to run the same graph test on the new network's answers and its code, by copying the same per-person ADNI files plus those two sets of codes from the cluster into this PC's memory, and deleting them when it's done?" Covered: this one run on the lab PC. Saved codes, no training, no graphics card, no commit. Not covered: more copies, a second copying of the files.

**The question.** The agnostic network of stage 482 gave better causal graphs than contrastive and the autoencoder, but its T1 and FLAIR codes agree badly (.231; contrastive .599). Stage 481 built the alignment into the training, and stage 486 found that this network's *answers* agree better than contrastive (.641) and still read more. **Do the better graphs survive the alignment?**

## Networks: 2 mm, step 20,000

| letter | network | numbers a scan | copies | saved by |
|---|---|---|---|---|
| **s** | **new network, its answers** (what its last layer says; already mixed by the study's fixed turn, so that they keep their own sizes) | 292 | **one** (seed 42) | 486 |
| **n** | new network, its code | 512 | **one** (seed 42) | 481 |
| **g** | agnostic fine detail without alignment, as in stage 482 | 512 | **one** (seed 42) | 476 |
| **c**, **e** | contrastive, autoencoder, before any fine detail | 512 | three | 333, 344 |
| q, r | contrastive, autoencoder, with hand-made fine detail; **beside** | 512 | three | 418 |

**The test is stage 482's**, that is the programs of stages 433 and 434 byte for byte, with s, n and g added. A single copy stands in all three places where they expect three. **No interval covers the luck of the training of s, n or g.** "Both scans" counts; one scan at a time is a second reading.

## Known before

- Stage 482, graphs with known links (F1, both scans / one scan): measured values .934; g .690 / .665; c .584 / .587; e .526 / .408; q .682 / .658; r .690 / .638. Five markers read (mean R2): g .196, c .172, e .184, q .211, r .199. Linked beyond age and sex: g and q to entorhinal tau, c and e to none. False links left (30 / 60 components): g .59 / .44, c .74 / .46, e .60 / .48. No marker keeps a direct brain link after correction.
- Stages 481 and 486, 253 measures read / agreement: s .307 / .641, n .321 / .512, g .322 / .231, c .268 / .599.
- **Not known:** any graph and any marker for s and n.

## Words

**1. Main: do the answers give better graphs? (A, both scans; s - c and s - e.)** Stage 331's test: seven brain measures read from the code, 400 made-up studies with known causes, PC in the 272 people no network saw.
- **BETTER GRAPH:** F1 at least .05 more, 95% interval above 0, and more than each of the other's three copies. **WORSE GRAPH:** the mirror image. Else **NO CLEAR DIFFERENCE**, which is not "the same".
- The same words for the new network's code (n - c, n - e), as a second reading.

**2. What does the alignment cost? (A, both scans; s - g, and s - n.)**
- **KEEPS THE GAIN:** the 95% interval lies above -.05, the smallest gap that counts in 1. **LOSES SOME:** at least .05 less with the interval below 0. Else **CAN'T TELL**.
- These intervals cover the people. Each side is one training, so a word here is about these two trainings.

**3. The real markers** (stage 482's words, for s and n against c and e):
- **B1**, five markers read, mean R2: **REAL DIFFERENCE** (at least .02, interval on one side of 0), **NO DIFFERENCE THAT COUNTS** (whole interval within .02), else **CAN'T TELL**. A star for one marker at 99%.
- **B2**, linked beyond age and sex: **LINKED** if p is below .05 after Holm's correction, now for 5 markers x 10 networks. It never means "no link".
- **C1**, false links left beside the code: **REAL DIFFERENCE** only if stage 434's word holds with 30 and with 60 components, the same way round; if only one says so, **HANGS ON THE NUMBER OF COMPONENTS**.
- **C2**, the real graph in 177 unseen people: **DIRECT** links after correction for 3 markers x 10 networks, pairs that stay linked, do networks differ. A link in one network and not in another is no sign that either is right. No arrows are claimed.
- **D**, described only: how often each marker is linked to each of seven brain measures, beside FreeSurfer's.

Not used: marker readings with scan settings taken out. They hang on a tie that rounding decides (stage 482, `AMENDMENT_2.md`).

## In one line, and what follows (anything new is asked for, never started)

- 1 says BETTER GRAPH against c **and** e, and 2 says KEEPS THE GAIN against g: **"the better graphs survive the alignment"**. Then the answers can carry the causal part of the paper too. Next: the same test with the two further copies of stage 487.
- 1 says BETTER GRAPH against both, 2 does not say KEEPS: "better graphs, but what the alignment costs is open" (CAN'T TELL) or "the alignment costs part of the gain" (LOSES SOME).
- Else: "better graphs are not shown for the answers". Then the code (n) is looked at, by the same words.

## Gates: if one fails, nothing is read until it is explained

1. Files: n and g are seed 42, step 20,000, 512 numbers; the 1,552 people in the same order. The answers made a second time, from n's code and the network's weights, are the saved ones within 1e-6; the mean T1-FLAIR correlation number by number in the 272 people is stage 486's (.8574 for s, .8005 for n) within 1e-6. The programs of stages 433 and 434 and the files that they checked are as frozen.
2. c42 and e42 made again give stage 433's saved pieces within 1e-6 (shuffled markers' R2 within .001, share of smallest penalties within .01), the readings with scan settings out apart; the seven old networks' link tests and all old known-answer numbers of stage 434 come out again within 1e-6.
3. **g made again gives stage 482's numbers** within 1e-6 (corrected p values apart: the family is larger now).
4. Stage 433's own gates and stage 434's pass with s, n and g among the networks.
5. Second programs agree: `again433.py` and `again434.py` with s, n and g added, by their own limits; graph scores of s, n, c42 and e42 by another reader and another PC within .002; part D's shares of s, n, c42, e42 and the measured values by that reader and PC within .02. For s, these programs use the answers made the second time.
6. No subject ID in anything kept.

## Plain explanations, named before the results

1. **Reading brain size well is enough** for a better graph here. That says nothing about disease.
2. **One copy.** The three copies of contrastive lie .06 apart in 1.
3. **Fewer numbers.** The answers are 292 a scan, not 512. A smaller code is easier to read from in few people, which can help or hurt s against n.
4. **The same people** have judged many stages, and g's result was known when these rules were written.
5. Few people: 177 to 272 miss many true links.

**Expected (mine):** 1: BETTER GRAPH against c (75%) and e (90%); F1 about .67 for s, .69 for n. 2: KEEPS THE GAIN against g (55%) and against n (65%), else CAN'T TELL. B1: CAN'T TELL against both (85%). B2: s linked to none or one marker. C1: hangs on the number of components against c (55%). C2: no direct marker link after correction (75%); Abeta42/40 - p-tau217 and p-tau217 - NfL stay linked (90%); no difference between networks (90%).

## People's files

Copied from the cluster into `/dev/shm/stage488_private` (this PC's memory, this account only): the files of `files.txt`, stage 482's list and three more (n's code, the answers, and their group check `made.json`). Each is compared with the cluster's checksum. Deleted when the group results are kept. The network's weights are already on this PC (`/data/natalia/stage486/aligned_42.pt`); they hold nothing of any person.
