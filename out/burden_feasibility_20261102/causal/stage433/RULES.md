# Stage 433: do the two additions give better causal graphs, and do they show in blood markers and tau PET?

Rules written 29 Dec 2026, before any new score of this stage was made or opened; the time of the freeze is in `frozen_at.txt`.
**Approved:** Natalia, 29 Dec 2026, 12:45:04 GMT: "Yes", to the offer of the project's assistant to test both additions, in the contrastive network and in the autoencoder, on the paper's causal graph test and then on real blood markers and tau PET, from saved networks. Not covered: training, graphics cards, commits, deleting anything.

**The two additions.** *Fine detail:* a second training task, the amount of fine detail nearby (stage 418, "L2"). *Small matches:* the code must also answer 256 small matches, answered by the same scan (stage 420) or by the other scan (stage 415).

## Networks: 512 numbers a scan, step 20,000, seeds 42, 1, 2

| letter | network | saved by |
|---|---|---|
| c, e | contrastive, autoencoder | 333, 344 |
| q, r | contrastive + fine detail, autoencoder + fine detail | 418 |
| a, b | contrastive + small matches of its own scan, autoencoder + the same | 420 |
| w | contrastive + small matches of the other scan | 415 |
| k, j, h, f | 1 mm: contrastive, autoencoder, contrastive + small matches of the other scan, 16 regions; **described only** | 406, 421, 330 |

a against b and q against r are the like-for-like pairs. "Both scans" is T1 and FLAIR side by side; "one scan" is the mean of the scores of T1 and of FLAIR. Stage 427's networks are still training and are left out. File, checksum, step and seed of each: `record.json`.

## Known before

- **Graph, both scans / one scan:** measured values .934; contrastive .584 / .587; autoencoder .526 / .408; contrastive + fine detail .682 / .658 (+.098 [.042, .154] and +.071 on contrastive); contrastive + small matches of the other scan .648 / .599. 1 mm (stage 339, at other steps): regions .635, contrastive .588, autoencoder .530.
- **Not known:** the graph of r, a, b and h, and every marker for every network in the table. Markers were read only from older networks (stage 281, reader fitted on everyone, new people, one scan): p-tau217 .09 / .06 (contrastive / autoencoder), Abeta42/40 .01 / .01, NfL .20 / .19, tau PET .15 to .16 / .11 to .12.
- **Readings of 253 FreeSurfer measures:** q .320, r .310, a .321, b .301, w .311, c .266, e .247.
- Stage 322 and 361 to 363: regional codes go with p-tau217, tau PET and NfL, not with Abeta42/40; a quarter of the p-tau217 link goes with site.

## A. The causal graph

Stage 331's test, its functions unchanged: seven measures read from the code, 400 made-up studies whose causes are known, PC with Fisher's z at .05 in the 272 people no network saw, F1 of the links between brain and table.

**Main comparisons, both scans:** q - r; a - b; r - e; b - e. The same with one scan is a second reading and changes no word.

- **REAL DIFFERENCE:** a gap of at least .05 whose 95% interval lies on one side of 0 (`graph331.versus`). Beside it stands that function's own, stricter word, which also asks that all nine pairs of seeds agree.
- Else **NO CLEAR DIFFERENCE**, which is not "the same".
- *The interval covers* which of the 272 people were drawn. *It doesn't cover* the luck of training (three seeds), the draw of the 400 studies (about .02) or the choice of the seven measures. Stage 344's interval, people and seeds together, is printed beside it; if it holds 0, the report says so.

Every other pair, 1 mm included, is described.

## B. Blood markers and tau PET

**Markers:** plasma p-tau217, Abeta42/40 and NfL (UPENN), tau PET of the entorhinal cortex and of the meta-temporal region (FTP, good quality), nearest the scan within 365 days, logarithms but for the ratio, then ranks turned into normal scores. **People:** stage 322's 1,129 with both scans on one visit, age, sex and APOE4. By stage 322's counts 831 have p-tau217 and Abeta42/40 (238 of them unseen by every network), 607 NfL (177), 607 tau PET (175).

### B1. How well is each marker read?

Main: the paper's reader (ridge, then a Gaussian kernel), five folds over everyone with the marker, **scored only on people no network saw**, as in stage 294. R2 of the marker itself.

- **Second reading, reader fitted and scored on unseen people only.** Networks partly learn their training people by heart, which can spoil a reader fitted on them. But it leaves 140 to 190 people to fit on. If its order of two networks differs from the main one, the report says so.
- **Beyond age and sex:** the share of what age, age squared and sex leave that the code adds. Then with site, with scan settings (T1, FLAIR and ADNI4 protocol, phase, field strength), and with both. These stand in the model without a penalty, and each person's own weight on them is counted in the leave-one-out error (stage 384's repair); classes of fewer than 8 people are joined.
- **Beside them:** age and sex alone; and, in the people who have them, the 253 FreeSurfer measures.

**Comparisons:** the eight pairs q - r, a - b, r - e, b - e, c - e, q - c, a - c, w - c, both scans, the marker itself. The word is read from the **mean of the five markers**:

- **REAL DIFFERENCE:** at least .02, 95% interval on one side of 0. **NO DIFFERENCE THAT COUNTS:** the whole interval within .02 of 0. Else **CAN'T TELL**.
- A single marker gets a star only if its 99% interval lies on one side of 0 and the gap is at least .02 (40 looks).
- The interval draws people and seeds again, 5,000 times, the same draws for both networks. The size that such a test finds 4 times in 5 (2.8 standard errors) is printed for every gap.

### B2. Is there a link beyond age and sex?

**Only people no network saw.** T asks whether people whose codes are alike have alike markers, once age, age squared and sex are taken out of both. No penalty is chosen, so the trap of leave-one-out after taking group means out can't arise. The three seeds count together. p from 20,000 shuffles, made in the space that the covariates leave free, the same shuffles for every network.

- **LINKED:** p below .05 after Holm's correction for 5 markers x 7 networks (2 mm), both scans.
- **The link stays** with site, with scan settings, or with both: LINKED again at that level, corrected in the same way. If not: "no longer shown", with the smallest planted link that this level finds 4 times in 5. That is never read as "no link". (A planted link is a share of what age, sex and labels leave of the marker, spread over the code's directions as the code spreads people.)
- T1 alone and FLAIR alone are second readings.

## C. The marker as one more node (described, no word)

Each marker beside the seven measures as read from both scans, stage 331's PC, in unseen people who have FreeSurfer and the marker; again with age and sex taken out, and in everyone (networks saw most of them). Reported: how often, in 400 subsets of 80%, the marker is linked to each measure, and how far the links agree (F1) with those from the FreeSurfer values of the same people in the same subsets. That is **agreement, not accuracy**: nobody knows the right graph. A shuffled marker shows how many links chance gives. The codes hold no regions, so nothing here says where in the brain.

## Gates: if one fails, nothing is read

1. Every code: named file and checksum, step 20,000, 512 numbers, the 1,552 people in the same order.
2. All saved graph scores of c, e, q and w (every seed, one scan and both) and of the measured values come out again within 1e-6.
3. Measured values at least .80; codes with shuffled people at most .10.
4. Shuffled markers (20 for each marker and network): mean R2 between -.05 and .01 in every setting. The share of fits at the smallest penalty is printed.
5. Numbers of people equal stage 322's.
6. `again433.py`, written without this program's functions, gives the same B1 numbers (both scans, the marker itself, 7 networks) within .002 and the same eight words (where they differ only because an interval's end lies within .003 of a line, CAN'T TELL stands), and B2's p values (age and sex) lead to the same LINKED or not, but for p values within .01 of the border after correction.
7. No subject ID in anything that leaves the cluster.

## Plain explanations, named before the results

1. **Age.** All five markers rise or fall with age, and so does the brain. R2 of the marker itself may be mostly age; that is why "beyond age and sex" stands beside it.
2. **Site.** Each site has its own patients and scanners. A link that goes when site is adjusted for may be either.
3. **A better reading of brain size is enough.** A code can read p-tau217 better only because it reads the hippocampus better. FreeSurfer's row shows what the usual measures give.
4. **The same 272 people** have judged many stages, and the fine-detail task and small matches were kept because they read well in them. The markers are new for these networks, the people are not.
5. In the autoencoder with small matches, contrastive learning is part of the training.

## Expected

A: r and b well above e (+.10 or more, real, 80%); q - r +.03, a - b +.02, no clear difference (75%). B1: c - e +.02 on the mean, can't tell (60%); additions +.01 to +.02, can't tell (65%); q - r and a - b within .01, can't tell or no difference (85%). B2: p-tau217, NfL and tau PET linked in most networks (75%), Abeta42/40 in none (85%); with site and settings most no longer shown (60%). C: links to the ventricle (NfL) and to hippocampus or entorhinal thickness (tau), unstable.
